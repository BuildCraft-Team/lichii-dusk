// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <limits>
#include <span>
#include <utility>
#include <vector>
#include <boost/container/small_vector.hpp>

#include "common/alignment.h"
#include "common/assert.h"
#include "common/common_funcs.h"
#include "common/common_types.h"
#include "common/div_ceil.h"
#include "common/logging.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/nx2_perf.h"

namespace VideoCommon {

constexpr u64 PAGES_PER_WORD = 64;
constexpr u64 BYTES_PER_PAGE = Core::DEVICE_PAGESIZE;
constexpr u64 BYTES_PER_WORD = PAGES_PER_WORD * BYTES_PER_PAGE;

enum class Type {
    CPU,
    GPU,
    CachedCPU,
    Untracked,
    Preflushable,
    Max
};

/// Page untracking a thread applies itself once it drops the buffer cache's lock
/// (RasterizerVulkan::OnCPUWrite): changing a page's host protection is a system call, and every
/// other thread drawing or reading waited for it. Only untracking waits: a page protected a little
/// longer traps a write that then finds it untracked, but a page tracked late lets a write through
/// unseen.
class DeferredPageCaching {
public:
    using Ranges = std::vector<std::pair<VAddr, size_t>>;
    using Apply = void (*)(void* tracker, std::span<const std::pair<VAddr, size_t>>, s32 delta);

    void Add(void* tracker, Apply apply, std::span<const std::pair<VAddr, size_t>> ranges,
             s32 delta) {
        if (ranges.empty()) {
            return;
        }
        if (!batches.empty()) {
            Batch& last = batches.back();
            if (last.tracker == tracker && last.apply == apply && last.delta == delta &&
                last.count != 0) {
                auto& prev = collected[last.begin + last.count - 1];
                if (prev.first + prev.second == ranges.front().first) {
                    for (const auto& [addr, size] : ranges) {
                        auto& tail = collected[last.begin + last.count - 1];
                        if (tail.first + tail.second == addr) {
                            tail.second += size;
                        } else {
                            collected.emplace_back(addr, size);
                            ++last.count;
                        }
                    }
                    return;
                }
            }
        }
        const size_t begin = collected.size();
        for (const auto& [addr, size] : ranges) {
            if (collected.size() > begin) {
                auto& prev = collected.back();
                if (prev.first + prev.second == addr) {
                    prev.second += size;
                    continue;
                }
            }
            collected.emplace_back(addr, size);
        }
        batches.push_back(Batch{tracker, apply, delta, begin, collected.size() - begin});
    }

    /// In the order they were made: one page can be untracked and tracked again in between.
    void ApplyAll() {
        for (const Batch& batch : batches) {
            batch.apply(batch.tracker,
                        std::span<const std::pair<VAddr, size_t>>(collected).subspan(batch.begin,
                                                                                    batch.count),
                        batch.delta);
        }
        batches.clear();
        collected.clear();
    }

    [[nodiscard]] bool Empty() const {
        return batches.empty();
    }

private:
    struct Batch {
        void* tracker;
        Apply apply;
        s32 delta;
        size_t begin;
        size_t count;
    };
    std::vector<Batch> batches;
    Ranges collected;
};

/// Set while the calling thread collects its page tracking changes instead of applying them.
inline thread_local DeferredPageCaching* t_deferred_page_caching{};

/// Lock-free 4 KiB tracked-page ownership bitmap mirroring the ~Untracked state of
/// BufferCache's MemoryTracker. Allows guest CPU threads in RasterizerVulkan::OnCPUWrite to
/// atomically claim the -1 untrack ownership and perform VirtualProtect without acquiring
/// buffer_cache.mutex, while preserving the exact invariant:
///   C_bc(page) == bit(page) + in_flight_untracks(page).
class TrackedPagesBitmap {
public:
    static constexpr size_t MAX_CPU_PAGE_BITS = 36;
    static constexpr size_t NUM_PAGES = 1ULL << (MAX_CPU_PAGE_BITS - Core::DEVICE_PAGEBITS);
    static constexpr size_t NUM_WORDS = NUM_PAGES / 64;

    void SetRange(VAddr addr, size_t size) noexcept {
        if (size == 0) {
            return;
        }
        const u64 first_page = addr >> Core::DEVICE_PAGEBITS;
        const u64 end_page =
            (std::min<u64>)(Common::DivCeil(addr + size, BYTES_PER_PAGE), NUM_PAGES);
        if (first_page >= end_page) {
            return;
        }
        u64 page = first_page;
        while (page < end_page) {
            const size_t word_idx = static_cast<size_t>(page >> 6);
            const u64 bit_start = page & 63;
            const u64 bit_count = (std::min<u64>)(64 - bit_start, end_page - page);
            const u64 mask =
                bit_count == 64 ? ~u64{0} : (((u64{1} << bit_count) - 1) << bit_start);
            words[word_idx].fetch_or(mask, std::memory_order_release);
            page += bit_count;
        }
    }

    void SetRanges(std::span<const std::pair<VAddr, size_t>> ranges) noexcept {
        for (const auto& [addr, size] : ranges) {
            SetRange(addr, size);
        }
    }

    [[nodiscard]] bool TestAndClearPage(VAddr page_addr) noexcept {
        const u64 page = page_addr >> Core::DEVICE_PAGEBITS;
        if (page >= NUM_PAGES) [[unlikely]] {
            return false;
        }
        const size_t word_idx = static_cast<size_t>(page >> 6);
        const u64 mask = u64{1} << (page & 63);
        if ((words[word_idx].load(std::memory_order_acquire) & mask) == 0) {
            return false;
        }
        return (words[word_idx].fetch_and(~mask, std::memory_order_acq_rel) & mask) != 0;
    }

    [[nodiscard]] u64 TestAndClearWord(size_t leaf_idx, u64 mask) noexcept {
        if (mask == 0 || leaf_idx >= NUM_WORDS) [[unlikely]] {
            return 0;
        }
        if ((words[leaf_idx].load(std::memory_order_acquire) & mask) == 0) [[likely]] {
            return 0;
        }
        return words[leaf_idx].fetch_and(~mask, std::memory_order_acq_rel) & mask;
    }

    template <typename Vec>
    void FilterAndClearRanges(Vec& ranges) noexcept {
        Vec filtered;
        filtered.reserve(ranges.size());
        const auto append_run = [&](VAddr run_addr, size_t run_size) {
            if (!filtered.empty() && filtered.back().first + filtered.back().second == run_addr) {
                filtered.back().second += run_size;
            } else {
                filtered.emplace_back(run_addr, run_size);
            }
        };
        for (const auto& [addr, size] : ranges) {
            if (size == 0) {
                continue;
            }
            const u64 first_page = addr >> Core::DEVICE_PAGEBITS;
            const u64 end_page =
                (std::min<u64>)(Common::DivCeil(addr + size, BYTES_PER_PAGE), NUM_PAGES);
            u64 page = first_page;
            while (page < end_page) {
                const size_t word_idx = static_cast<size_t>(page >> 6);
                const u64 bit_start = page & 63;
                const u64 bit_count = (std::min<u64>)(64 - bit_start, end_page - page);
                const u64 mask =
                    bit_count == 64 ? ~u64{0} : (((u64{1} << bit_count) - 1) << bit_start);
                if ((words[word_idx].load(std::memory_order_acquire) & mask) != 0) {
                    u64 owned = words[word_idx].fetch_and(~mask, std::memory_order_acq_rel) & mask;
                    if (owned == mask) {
                        append_run(page << Core::DEVICE_PAGEBITS,
                                   static_cast<size_t>(bit_count) * BYTES_PER_PAGE);
                    } else if (owned != 0) {
                        const u64 word_base = static_cast<u64>(word_idx) << 6;
                        size_t offset = 0;
                        while (owned != 0) {
                            const size_t empty_bits = std::countr_zero(owned);
                            offset += empty_bits;
                            owned >>= empty_bits;
                            const size_t ones = std::countr_one(owned);
                            append_run((word_base + offset) << Core::DEVICE_PAGEBITS,
                                       ones * BYTES_PER_PAGE);
                            owned = ones < 64 ? (owned >> ones) : 0;
                            offset += ones;
                        }
                    }
                }
                page += bit_count;
            }
        }
        ranges.swap(filtered);
    }

private:
    std::array<std::atomic<u64>, NUM_WORDS> words{};
};

/// Lock-free 3-level hierarchical dirty-page bitmap for async guest CPU writes
/// (TryAsyncOnCPUWrite -> DrainPendingCpuWrites).
class PendingOcwBitmap {
public:
    static constexpr size_t NUM_PAGES = TrackedPagesBitmap::NUM_PAGES; // 1 << 24
    static constexpr size_t NUM_LEAF = NUM_PAGES / 64;                 // 262,144 (2 MiB)
    static constexpr size_t NUM_L1 = NUM_LEAF / 64;                    // 4,096   (32 KiB)
    static constexpr size_t NUM_L0 = NUM_L1 / 64;                      // 64      (512 B)
    static_assert(NUM_L0 == 64, "root u64 must cover all L0 summary words");

    [[nodiscard]] bool Empty() const noexcept {
        return root.load(std::memory_order_acquire) == 0;
    }

    void MarkLeafWord(size_t leaf_idx, u64 page_mask) noexcept {
        if (page_mask == 0 || leaf_idx >= NUM_LEAF) [[unlikely]] {
            return;
        }
        const size_t l1_idx = leaf_idx >> 6;
        const size_t l0_idx = l1_idx >> 6;
        leaf[leaf_idx].fetch_or(page_mask, std::memory_order_seq_cst);
        l1[l1_idx].fetch_or(u64{1} << (leaf_idx & 63), std::memory_order_seq_cst);
        l0[l0_idx].fetch_or(u64{1} << (l1_idx & 63), std::memory_order_seq_cst);
        root.fetch_or(u64{1} << l0_idx, std::memory_order_seq_cst);
    }

    template <typename Func>
    void Drain(Func&& func) noexcept {
        u64 r = root.exchange(0, std::memory_order_seq_cst);
        while (r != 0) {
            const size_t l0_idx = static_cast<size_t>(std::countr_zero(r));
            r &= r - 1;
            u64 w0 = l0[l0_idx].exchange(0, std::memory_order_seq_cst);
            while (w0 != 0) {
                const size_t l1_bit = static_cast<size_t>(std::countr_zero(w0));
                w0 &= w0 - 1;
                const size_t l1_idx = (l0_idx << 6) | l1_bit;
                u64 w1 = l1[l1_idx].exchange(0, std::memory_order_seq_cst);
                while (w1 != 0) {
                    const size_t lf_bit = static_cast<size_t>(std::countr_zero(w1));
                    w1 &= w1 - 1;
                    const size_t leaf_idx = (l1_idx << 6) | lf_bit;
                    const u64 bits = leaf[leaf_idx].exchange(0, std::memory_order_seq_cst);
                    if (bits != 0) {
                        func(leaf_idx, bits);
                    }
                }
            }
        }
    }

private:
    alignas(64) std::atomic<u64> root{0};
    alignas(64) std::array<std::atomic<u64>, NUM_L0> l0{};
    std::array<std::atomic<u64>, NUM_L1> l1{};
    std::array<std::atomic<u64>, NUM_LEAF> leaf{};
};

template <class DeviceTracker, size_t stack_words, size_t size_bytes>
struct WordManager {
    using CollectedRanges = boost::container::small_vector<std::pair<VAddr, size_t>, 16>;

    static constexpr size_t num_words = Common::DivCeil(size_bytes, BYTES_PER_WORD);
    static_assert(num_words <= 64, "clean_words holds a bit per word");

    explicit WordManager(VAddr cpu_addr_, DeviceTracker& tracker_,
                         TrackedPagesBitmap* tracked_pages_ = nullptr)
        : tracker{&tracker_}, tracked_pages{tracked_pages_}, cpu_addr{cpu_addr_} {
        std::fill_n(heap.data() + size_t(Type::CPU) * num_words, num_words, ~u64{0});
        std::fill_n(heap.data() + size_t(Type::Untracked) * num_words, num_words, ~u64{0});
        // Clean up tailing bits
        u64 const last_word_size = size_bytes % BYTES_PER_WORD;
        u64 const last_local_page = Common::DivCeil(last_word_size, BYTES_PER_PAGE);
        u64 const shift = (PAGES_PER_WORD - last_local_page) % PAGES_PER_WORD;
        u64 const last_word = (~u64{0} << shift) >> shift;
        heap[num_words * size_t(Type::CPU) + num_words - 1] = last_word;
        heap[num_words * size_t(Type::Untracked) + num_words - 1] = last_word;
        for (size_t index = 0; index < num_words; ++index) {
            NoteCleanWord(index);
        }
    }
    explicit WordManager() = default;

    static u64 ExtractBits(u64 word, size_t page_start, size_t page_end) {
        constexpr size_t number_bits = sizeof(u64) * 8;
        const size_t limit_page_end = number_bits - (std::min)(page_end, number_bits);
        u64 bits = (word >> page_start) << page_start;
        bits = (bits << limit_page_end) >> limit_page_end;
        return bits;
    }

    static std::pair<size_t, size_t> GetWordPage(VAddr address) {
        const size_t converted_address = size_t(address);
        const size_t word_number = converted_address / BYTES_PER_WORD;
        const size_t amount_pages = converted_address % BYTES_PER_WORD;
        return std::make_pair(word_number, amount_pages / BYTES_PER_PAGE);
    }

    template <typename Func>
    void IterateWords(size_t offset, size_t size, Func&& func) const {
        using FuncReturn = std::invoke_result_t<Func, std::size_t, u64>;
        const size_t start = size_t(std::max<s64>(s64(offset), 0LL));
        const size_t end = size_t(std::max<s64>(s64(offset + size), 0LL));
        if (!(start >= size_bytes || end <= start)) {
            auto [start_word, start_page] = GetWordPage(start);
            auto [end_word, end_page] = GetWordPage(end + BYTES_PER_PAGE - 1ULL);
            start_word = (std::min)(start_word, num_words);
            end_word = (std::min)(end_word, num_words);
            const size_t diff = end_word - start_word;
            end_word += (end_page + PAGES_PER_WORD - 1ULL) / PAGES_PER_WORD;
            end_word = (std::min)(end_word, num_words);
            end_page += diff * PAGES_PER_WORD;
            constexpr u64 base_mask{~0ULL};
            for (size_t word_index = start_word; word_index < end_word; word_index++) {
                const u64 mask = ExtractBits(base_mask, start_page, end_page);
                start_page = 0;
                end_page -= PAGES_PER_WORD;
                if constexpr (std::is_same_v<FuncReturn, bool>) { // bool return
                    if (func(word_index, mask))
                        return;
                } else {
                    func(word_index, mask);
                }
            }
        }
    }

    template <typename Func>
    void IteratePages(u64 mask, Func&& func) const {
        size_t offset = 0;
        while (mask != 0) {
            const size_t empty_bits = std::countr_zero(mask);
            offset += empty_bits;
            mask = mask >> empty_bits;

            const size_t continuous_bits = std::countr_one(mask);
            func(offset, continuous_bits);
            mask = continuous_bits < PAGES_PER_WORD ? (mask >> continuous_bits) : 0;
            offset += continuous_bits;
        }
    }

    /// ChangeRegionState(Type::CPU, true, ...) leaving the pages tracked (Untracked unchanged):
    /// pages tracked now stay tracked, so clearing the bits later tracks nothing again.
    void MarkWrittenTracked(u64 dirty_addr, u64 size) noexcept {
        std::span<u64> cpu_words = Span(Type::CPU);
        std::span<u64> cached_words = Span(Type::CachedCPU);
        IterateWords(dirty_addr - cpu_addr, size, [&](size_t index, u64 mask) {
            cpu_words[index] |= mask;
            cached_words[index] &= ~mask;
            NoteCleanWord(index);
        });
    }

    void MarkPageCpuModifiedAlreadyUntracked(VAddr page_addr) noexcept {
        const auto [word_index, bit_index] = GetWordPage(page_addr - cpu_addr);
        if (word_index >= num_words) [[unlikely]] {
            return;
        }
        const u64 mask = u64{1} << bit_index;
        Span(Type::CPU)[word_index] |= mask;
        Span(Type::Untracked)[word_index] |= mask;
        Span(Type::CachedCPU)[word_index] &= ~mask;
        NoteCleanWord(word_index);
    }

    void MarkWordCpuModifiedAlreadyUntracked(size_t word_index, u64 dirty_mask) noexcept {
        if (word_index >= num_words || dirty_mask == 0) [[unlikely]] {
            return;
        }
        Span(Type::CPU)[word_index] |= dirty_mask;
        Span(Type::Untracked)[word_index] |= dirty_mask;
        Span(Type::CachedCPU)[word_index] &= ~dirty_mask;
        NoteCleanWord(word_index);
    }

    /// @brief Change the state of a range of pages
    /// @param type          Type of the page
    /// @param enable        If enabling or disabling
    /// @param dirty_addr    Base address to mark or unmark as modified
    /// @param size          Size in bytes to mark or unmark as modified
    void ChangeRegionState(Type type, bool enable, u64 dirty_addr, u64 size) noexcept {
        std::span<u64> state_words = Span(type);
        [[maybe_unused]] std::span<u64> untracked_words = Span(Type::Untracked);
        [[maybe_unused]] std::span<u64> cached_words = Span(Type::CachedCPU);
        CollectedRanges ranges;
        IterateWords(dirty_addr - cpu_addr, size, [&](size_t index, u64 mask) {
            if (type == Type::CPU || type == Type::CachedCPU) {
                CollectChangedRanges(!enable, index, untracked_words[index], mask, ranges);
            }
            if (enable) {
                state_words[index] |= mask;
                if (type == Type::CPU || type == Type::CachedCPU)
                    untracked_words[index] |= mask;
                if (type == Type::CPU)
                    cached_words[index] &= ~mask;
            } else {
                if (type == Type::CPU)
                    cached_words[index] &= ~(state_words[index] & mask);
                state_words[index] &= ~mask;
                if (type == Type::CPU || type == Type::CachedCPU)
                    untracked_words[index] &= ~mask;
            }
            if (type == Type::CPU || type == Type::CachedCPU) {
                NoteCleanWord(index);
            }
        });
        if (!ranges.empty()) {
            ApplyCollectedRanges(ranges, (!enable) ? 1 : -1);
        }
    }

    /// @brief Loop over each page in the given range.
    /// Turn off those bits and notify the tracker if needed. Call the given function on each turned off range.
    /// @param type            Type of the address
    /// @param clear           Whetever to clear
    /// @param query_cpu_range Base CPU address to loop over
    /// @param size            Size in bytes of the CPU range to loop over
    /// @param func            Function to call for each turned off region
    template <typename Func>
    void ForEachModifiedRange(Type type, bool clear, VAddr query_cpu_range, s64 size, Func&& func,
                              CollectedRanges* batch_ranges = nullptr) {
        //static_assert(type != Type::Untracked);
        std::span<u64> state_words = Span(type);
        std::span<u64> untracked_words = Span(Type::Untracked);
        std::span<u64> cached_words = Span(Type::CachedCPU);
        size_t const offset = query_cpu_range - cpu_addr;
        bool pending = false;
        size_t pending_offset{};
        size_t pending_pointer{};
        const auto release = [&]() {
            func(cpu_addr + pending_offset * BYTES_PER_PAGE,
                 (pending_pointer - pending_offset) * BYTES_PER_PAGE);
        };
        CollectedRanges local_ranges;
        CollectedRanges& ranges = batch_ranges ? *batch_ranges : local_ranges;
        IterateWords(offset, size, [&](size_t index, u64 mask) {
            if (type == Type::GPU)
                mask &= ~untracked_words[index];
            const u64 word = state_words[index] & mask;
            if (word == 0 &&
                (!clear || ((type != Type::CPU && type != Type::CachedCPU) ||
                            (untracked_words[index] & mask) == 0))) {
                return;
            }
            if (clear) {
                if (type == Type::CPU || type == Type::CachedCPU) {
                    CollectChangedRanges(true, index, untracked_words[index], mask, ranges);
                }
                state_words[index] &= ~mask;
                if (type == Type::CPU || type == Type::CachedCPU)
                    untracked_words[index] &= ~mask;
                if (type == Type::CPU)
                    cached_words[index] &= ~word;
                if (type == Type::CPU || type == Type::CachedCPU)
                    NoteCleanWord(index);
            }
            const size_t base_offset = index * PAGES_PER_WORD;
            IteratePages(word, [&](size_t pages_offset, size_t pages_size) {
                if (!pending) {
                    pending_offset = base_offset + pages_offset;
                    pending_pointer = base_offset + pages_offset + pages_size;
                    pending = true;
                } else if (pending_pointer == base_offset + pages_offset) {
                    pending_pointer += pages_size;
                } else {
                    func(cpu_addr + pending_offset * BYTES_PER_PAGE, (pending_pointer - pending_offset) * BYTES_PER_PAGE);
                    pending_offset = base_offset + pages_offset;
                    pending_pointer = base_offset + pages_offset + pages_size;
                }
            });
        });
        if (pending) {
            release();
        }
        if (batch_ranges == nullptr && !local_ranges.empty()) {
            ApplyCollectedRanges(local_ranges, 1);
        }
    }

    /// @brief Returns true when a region has been modified
    /// @param type   Type of region
    /// @param offset Offset in bytes from the start of the buffer
    /// @param size   Size in bytes of the region to query for modifications
    [[nodiscard]] bool IsRegionModified(Type type, u64 offset, u64 size) const noexcept {
        //static_assert(type != Type::Untracked);
        const std::span<const u64> state_words = Span(type);
        const std::span<const u64> untracked_words = Span(Type::Untracked);
        bool result = false;
        IterateWords(offset, size, [&](size_t index, u64 mask) {
            if (type == Type::GPU)
                mask &= ~untracked_words[index];
            return (state_words[index] & mask) != 0 ? (result = true) : false;
        });
        return result;
    }

    /// @brief Returns a begin end pair with the inclusive modified region
    /// @param offset Offset in bytes from the start of the buffer
    /// @param size   Size in bytes of the region to query for modifications
    [[nodiscard]] std::pair<u64, u64> ModifiedRegion(Type type, u64 offset, u64 size) const noexcept {
        //static_assert(type != Type::Untracked);
        const std::span<const u64> state_words = Span(type);
        const std::span<const u64> untracked_words = Span(Type::Untracked);
        u64 begin = (std::numeric_limits<u64>::max)(), end = 0;
        IterateWords(offset, size, [&](size_t index, u64 mask) {
            if (type == Type::GPU)
                mask &= ~untracked_words[index];
            const u64 word = state_words[index] & mask;
            if (word != 0) {
                const u64 local_page_begin = std::countr_zero(word);
                const u64 local_page_end = PAGES_PER_WORD - std::countl_zero(word);
                const u64 page_index = index * PAGES_PER_WORD;
                begin = (std::min)(begin, page_index + local_page_begin);
                end = page_index + local_page_end;
            }
        });
        return begin < end ? std::make_pair<u64, u64>(begin * BYTES_PER_PAGE, end * BYTES_PER_PAGE)
            : std::make_pair<u64, u64>(0, 0);
    }

    void FlushCachedWrites() noexcept {
        auto const cached_words = Span(Type::CachedCPU);
        auto const untracked_words = Span(Type::Untracked);
        auto const cpu_words = Span(Type::CPU);
        CollectedRanges ranges;
        for (u64 word_index = 0; word_index < num_words; ++word_index) {
            const u64 cached_bits = cached_words[word_index];
            CollectChangedRanges(false, word_index, untracked_words[word_index], cached_bits, ranges);
            untracked_words[word_index] |= cached_bits;
            cpu_words[word_index] |= cached_bits;
            cached_words[word_index] = 0;
            NoteCleanWord(word_index);
        }
        if (!ranges.empty()) {
            ApplyCollectedRanges(ranges, -1);
        }
    }

    /// @brief Notify tracker about changes in the CPU tracking state of a word in the buffer
    /// @param add_to_tracker If add to tracker (selects changed bits)
    /// @param word_index     Index to the word to notify to the tracker
    /// @param current_bits   Current state of the word
    /// @param new_bits       New state of the word
    /// @tparam add_to_tracker True when the tracker should start tracking the new pages
    void CollectChangedRanges(bool add_to_tracker, u64 word_index, u64 current_bits, u64 new_bits, CollectedRanges& out_ranges) const {
        u64 changed_bits = (add_to_tracker ? current_bits : ~current_bits) & new_bits;
        VAddr addr = cpu_addr + word_index * BYTES_PER_WORD;
        IteratePages(changed_bits, [&](size_t offset, size_t size) {
            out_ranges.emplace_back(addr + offset * BYTES_PER_PAGE, size * BYTES_PER_PAGE);
        });
    }

    static void ApplyRanges(DeviceTracker* tracker, TrackedPagesBitmap* tracked_pages,
                            CollectedRanges& ranges, int delta) {
        if (ranges.empty())
            return;
        std::sort(ranges.begin(), ranges.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        if (!Nx2Perf::Verify()) {
            CoalesceInPlace(ranges);
            if (delta < 0 && tracked_pages != nullptr) {
                tracked_pages->FilterAndClearRanges(ranges);
                if (ranges.empty()) {
                    return;
                }
            }
            if (t_deferred_page_caching != nullptr) {
                ASSERT_MSG(delta < 0, "deferred page caching was asked to track pages");
                if (delta < 0) {
                    t_deferred_page_caching->Add(
                        tracker,
                        [](void* deferred_tracker, std::span<const std::pair<VAddr, size_t>> runs,
                           s32 run_delta) {
                            static_cast<DeviceTracker*>(deferred_tracker)
                                ->UpdatePagesCachedBatch(runs, run_delta);
                        },
                        ranges, delta);
                    ranges.clear();
                    return;
                }
            }
            tracker->UpdatePagesCachedBatch(
                std::span<const std::pair<VAddr, size_t>>(ranges.data(), ranges.size()), delta);
            if (delta > 0 && tracked_pages != nullptr) {
                tracked_pages->SetRanges(
                    std::span<const std::pair<VAddr, size_t>>(ranges.data(), ranges.size()));
            }
            ranges.clear();
            return;
        }
        // Coalesce adjacent/contiguous ranges
        std::vector<std::pair<VAddr, size_t>> coalesced;
        coalesced.reserve(ranges.size());
        VAddr cur_addr = ranges[0].first;
        size_t cur_size = static_cast<size_t>(ranges[0].second);
        for (size_t i = 1; i < ranges.size(); ++i) {
            if (cur_addr + cur_size == ranges[i].first) {
                cur_size += static_cast<size_t>(ranges[i].second);
            } else {
                coalesced.emplace_back(cur_addr, cur_size);
                cur_addr = ranges[i].first;
                cur_size = static_cast<size_t>(ranges[i].second);
            }
        }
        coalesced.emplace_back(cur_addr, cur_size);
        CoalesceInPlace(ranges);
        static std::atomic<u32> logged{};
        if (!std::ranges::equal(ranges, coalesced) &&
            logged.fetch_add(1, std::memory_order_relaxed) < 64) {
            LOG_ERROR(HW_GPU, "Nx2Perf texture-writes: tracker runs from {:#x} coalesced differently",
                      coalesced.front().first);
        }
        if (delta < 0 && tracked_pages != nullptr) {
            tracked_pages->FilterAndClearRanges(coalesced);
            if (coalesced.empty()) {
                ranges.clear();
                return;
            }
        }
        // Use batch API to reduce lock acquisitions and contention.
        tracker->UpdatePagesCachedBatch(coalesced, delta);
        if (delta > 0 && tracked_pages != nullptr) {
            tracked_pages->SetRanges(coalesced);
        }
        ranges.clear();
    }

    void ApplyCollectedRanges(CollectedRanges& ranges, int delta) const {
        ApplyRanges(tracker, tracked_pages, ranges, delta);
    }

    /// Merges the contiguous neighbours of sorted, disjoint runs where they lie (no copy).
    static void CoalesceInPlace(CollectedRanges& ranges) noexcept {
        size_t last = 0;
        for (size_t i = 1; i < ranges.size(); ++i) {
            if (ranges[last].first + ranges[last].second == ranges[i].first) {
                ranges[last].second += ranges[i].second;
            } else {
                ranges[++last] = ranges[i];
            }
        }
        ranges.resize(last + 1);
    }

    /// @brief Notify tracker about changes in the CPU tracking state of a word in the buffer
    /// @param add_to_tracker True when the tracker should start tracking the new pages
    /// @param word_index   Index to the word to notify to the tracker
    /// @param current_bits Current state of the word
    /// @param new_bits     New state of the word
    void NotifyRasterizer(bool add_to_tracker, u64 word_index, u64 current_bits, u64 new_bits) const {
        u64 changed_bits = (add_to_tracker ? current_bits : ~current_bits) & new_bits;
        VAddr addr = cpu_addr + word_index * BYTES_PER_WORD;
        IteratePages(changed_bits, [&](size_t offset, size_t size) {
            tracker->UpdatePagesCachedCount(addr + offset * BYTES_PER_PAGE, size * BYTES_PER_PAGE, add_to_tracker ? 1 : -1);
        });
    }

    std::span<u64> Span(Type type) noexcept {
        return std::span<u64>(heap.data() + num_words * size_t(type), num_words);
    }

    std::span<const u64> Span(Type type) const noexcept {
        return std::span<const u64>(heap.data() + num_words * size_t(type), num_words);
    }

    /// Words of [first_word, last_word] that are not clean, one bit each. A clean word has no CPU
    /// or Untracked page, so an upload over it finds and changes nothing.
    [[nodiscard]] u64 DirtyWords(size_t first_word, size_t last_word) const noexcept {
        const u64 mask = (~u64{0} >> (63 - (last_word - first_word))) << first_word;
        return mask & ~clean_words;
    }

    [[nodiscard]] bool AllClean() const noexcept {
        constexpr u64 all_mask = num_words == 64 ? ~u64{0} : ((u64{1} << num_words) - 1);
        return (clean_words & all_mask) == all_mask;
    }

    /// True when a range lying within one 64-page word has no CPU or Untracked page set.
    [[nodiscard]] bool IsSingleWordClean(u64 offset, u64 size) const noexcept {
        const size_t word_index = offset / BYTES_PER_WORD;
        const size_t first_bit = (offset % BYTES_PER_WORD) / BYTES_PER_PAGE;
        const size_t last_bit = ((offset + size - 1) % BYTES_PER_WORD) / BYTES_PER_PAGE;
        const u64 mask = (~u64{0} >> (63 - (last_bit - first_bit))) << first_bit;
        return ((heap[word_index] | heap[num_words * size_t(Type::Untracked) + word_index]) &
                mask) == 0;
    }

    /// Recounts the clean words: true when clean_words matches the CPU and Untracked words.
    [[nodiscard]] bool CleanWordsHold() const noexcept {
        const std::span<const u64> cpu_words = Span(Type::CPU);
        const std::span<const u64> untracked_words = Span(Type::Untracked);
        for (size_t index = 0; index < num_words; ++index) {
            const bool clean = (cpu_words[index] | untracked_words[index]) == 0;
            if (((clean_words >> index) & 1) != u64{clean}) {
                return false;
            }
        }
        return true;
    }

    void NoteCleanWord(size_t index) noexcept {
        const bool clean = (heap[index] | heap[num_words * size_t(Type::Untracked) + index]) == 0;
        clean_words = (clean_words & ~(u64{1} << index)) | (u64{clean} << index);
    }

    std::array<u64, size_t(Type::Max) * num_words> heap = {};
    /// Bit per word, set while the word has no CPU and no Untracked page (DirtyWords). Every
    /// change to those words updates it: a per-word form of PR #161's upload_words count.
    u64 clean_words = 0;
    DeviceTracker* tracker = nullptr;
    TrackedPagesBitmap* tracked_pages = nullptr;
    VAddr cpu_addr = 0;
};

} // namespace VideoCommon
