// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/* virtual_buffer.h */
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <bit>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#include <sys/mman.h>
#endif

#include "common/alignment.h"
#include "common/assert.h"

namespace Common {

#ifdef _WIN32
constexpr u64 HostPageSize = 0x1000;
constexpr u64 HostPageBits = 12;
constexpr u64 HostPageMask = ~(HostPageSize - 1);
bool CommitVectorPage(uintptr_t addr) noexcept;
#else
inline const u64 HostPageSize = sysconf(_SC_PAGESIZE);
inline const u64 HostPageBits = std::countr_zero(HostPageSize);
inline const u64 HostPageMask = ~(HostPageSize - 1);
#endif

void* AllocateMemoryPages(std::size_t size) noexcept;
void FreeMemoryPages(void* base, std::size_t size) noexcept;

/// A large page-aligned buffer that has optimized memory usage for zero-writes.
template <typename T>
    // MSVC doesn't regard structs with atomics as trivially copyable
    // requires std::is_trivially_copyable_v<T>
class SparseLargeVector final {
public:
    constexpr SparseLargeVector() = default;

    explicit SparseLargeVector(std::size_t count) noexcept
        : alloc_size{count * sizeof(T)}, element_count{count} {
        base_ptr = static_cast<T*>(AllocateMemoryPages(alloc_size));

        // each item in vector holds information for 64 pages
        auto denom = HostPageSize * 64;
        committed_pages = std::vector<std::atomic<u64>>((alloc_size + denom - 1) / denom);
        committed_ptr = committed_pages.data();
    }

    ~SparseLargeVector() noexcept {
        FreeMemoryPages(base_ptr, alloc_size);
    }

    SparseLargeVector(const SparseLargeVector&) = delete;
    SparseLargeVector& operator=(const SparseLargeVector&) = delete;
    SparseLargeVector(SparseLargeVector&& other) = delete;
    SparseLargeVector& operator=(SparseLargeVector&& other) = delete;

    void ResizeAndClear(std::size_t count) noexcept {
        if (auto const new_size = count * sizeof(T); new_size != alloc_size) {
            FreeMemoryPages(base_ptr, alloc_size);
            alloc_size = new_size;
            element_count = count;
            base_ptr = static_cast<T*>(AllocateMemoryPages(alloc_size));

            auto denom = HostPageSize * 64;
            committed_pages = std::vector<std::atomic<u64>>((alloc_size + denom - 1) / denom);
            committed_ptr = committed_pages.data();
        }
    }

    /// Returns a reference to the value of the requested index and allocates memory if needed.
    T& GetAndFault(std::size_t index) noexcept {
        if (index >= element_count) [[unlikely]] {
            UNREACHABLE_MSG("Out of bounds RW access on SparseLargeVector @ {}", index);
        }

        if (!IsCommittedPage(index) && !CommitPage(index)) {
            UNREACHABLE_MSG("Cannot access SparseLargeVector index {} with RW permission", index);
        }
        return base_ptr[index];
    }

    /// Returns a reference to the value of the requested index if initialized, or will otherwise return a zero-initialized object.
    const T& GetOrDefault(std::size_t index) const noexcept {
#ifdef _WIN32
        if (!IsCommittedPage(index)) {
            return *reinterpret_cast<const T*>(&default_val);
        }
#endif
        // On non-Windows, OS page table should optimize this by pointing to a zero page if unallocated.
        return base_ptr[index];
    }

    void Set(std::size_t index, const T& value) noexcept {
        if (index >= element_count) [[unlikely]] {
            LogOutOfBounds(index);
            return;
        }
        if (IsCommittedPage(index) || CommitPage(index))
            base_ptr[index] = value;
    }

    void ZeroRegion(std::size_t start, std::size_t end_) noexcept {
        if (start >= end_) {
            return;
        }
        u64 base = reinterpret_cast<u64>(&base_ptr[start]);
        const u64 end = reinterpret_cast<u64>(&base_ptr[end_]);

        const u64 end_page = AlignUp(base, HostPageSize);
        const u64 first_size = (std::min)(end_page, end) - base;

        if (IsCommittedPage(start)) {
            std::memset(reinterpret_cast<void*>(base), 0, first_size);
        }

        if (end <= end_page)
            return;

        base = end_page;

        for (u64 page = base; page < end; page += HostPageSize) {
            if (!IsCommittedPage((page - reinterpret_cast<u64>(base_ptr)) / sizeof(T))) {
                continue;
            }

            std::memset(reinterpret_cast<void*>(page), 0, (std::min)(HostPageSize, end - page));
        }
    }

    void CommitRegion(size_t index, size_t end_) {
        if (index >= end_) {
            return;
        }
        const u64 first_page = (static_cast<u64>(index) * sizeof(T)) >> HostPageBits;
        const u64 last_page = ((static_cast<u64>(end_) * sizeof(T)) - 1) >> HostPageBits;
        if (first_page == last_page) [[likely]] {
            if ((committed_ptr[first_page >> 6].load(std::memory_order_acquire) &
                 (1ULL << (first_page & 63))) != 0) [[likely]] {
                return;
            }
            CommitPage(index);
            return;
        }
        const u64 base = static_cast<u64>(index) * sizeof(T);
        const u64 end = static_cast<u64>(end_) * sizeof(T);

        for (u64 page = AlignDown(base, HostPageSize); page < end; page += HostPageSize) {
            if (!IsCommittedPage(page / sizeof(T))) {
                CommitPage(page / sizeof(T));
            }
        }
    }

#if defined(__GNUC__) || defined(__clang__)
    [[nodiscard, gnu::always_inline]] inline bool IsCommittedPage(std::size_t index) const noexcept {
#elif defined(_MSC_VER)
    [[nodiscard]] __forceinline bool IsCommittedPage(std::size_t index) const noexcept {
#else
    [[nodiscard]] inline bool IsCommittedPage(std::size_t index) const noexcept {
#endif
        if (index >= element_count) [[unlikely]] {
            LogOutOfBounds(index);
            return false;
        }

        const std::size_t page = (index * sizeof(T)) >> HostPageBits;
        const u64 val = committed_ptr[page >> 6].load(std::memory_order_acquire);
        return ((val >> (page & 63)) & 1ULL) != 0;
    }

    [[nodiscard]] constexpr T& GetUnchecked(std::size_t index) noexcept {
        return base_ptr[index];
    }

    [[nodiscard]] constexpr const T& GetUnchecked(std::size_t index) const noexcept {
        return base_ptr[index];
    }

    [[nodiscard]] constexpr const T& operator[](std::size_t index) const noexcept {
        return GetOrDefault(index);
    }

    [[nodiscard]] constexpr const T* data() const noexcept {
        return base_ptr;
    }

    [[nodiscard]] constexpr std::size_t size() const noexcept {
        return element_count;
    }

private:
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((noinline, cold))
#elif defined(_MSC_VER)
    __declspec(noinline)
#endif
    void LogOutOfBounds(std::size_t index) const noexcept {
        LOG_CRITICAL(Common_Memory, "Out of bounds access on large vector @ {}", index);
    }

    bool CommitPage(std::size_t index) noexcept {
        auto page_index = (index * sizeof(T)) >> HostPageBits;
        auto page = reinterpret_cast<uintptr_t>(base_ptr + index) & HostPageMask;
#if defined(_WIN32)
        if (!CommitVectorPage(page)) {
            return false;
        }
#else
        if (mprotect(reinterpret_cast<void*>(page), HostPageSize, PROT_READ | PROT_WRITE) != 0) {
            LOG_ERROR(Common_Memory, "Failed to commit large buffer region at index {}, error {}", index, strerror(errno));
            return false;
        }
#endif

        committed_ptr[page_index >> 6].fetch_or(1ULL << (page_index & 63), std::memory_order_release);
        return true;
    }

    std::size_t alloc_size{};
    std::size_t element_count{};
    T* base_ptr{};
    std::atomic<u64>* committed_ptr{};

    std::vector<std::atomic<u64>> committed_pages{};
#ifdef _WIN32
    const std::array<u8, sizeof(T)> default_val{};
#endif
};

} // namespace Common
