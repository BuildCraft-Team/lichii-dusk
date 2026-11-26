// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <atomic>

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#include "common/assert.h"
#include "common/bit_field.h"
#include "common/common_types.h"
#include "core/hardware_properties.h"
#include "core/hle/kernel/k_auto_object.h"
#include "core/hle/kernel/k_spin_lock.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/svc_common.h"
#include "core/hle/kernel/svc_results.h"
#include "core/hle/result.h"

namespace Kernel {

class KernelCore;

class KHandleTable {
    LICHII_NON_COPYABLE(KHandleTable);
    LICHII_NON_MOVEABLE(KHandleTable);

public:
    static constexpr size_t MaxTableSize = 1024;

public:
    explicit KHandleTable(KernelCore& kernel) {}

    Result Initialize(KernelCore& kernel, s32 size) {
        // Check that the table size is valid.
        R_UNLESS(size <= static_cast<s32>(MaxTableSize), ResultOutOfMemory);

        // Lock.
        KScopedDisableDispatch dd{kernel};
        ScopedWriteLock lk{*this};

        // Initialize all fields.
        m_max_count = 0;
        m_table_size = static_cast<s16>((size <= 0) ? MaxTableSize : size);
        m_next_linear_id = MinLinearId;
        m_count = 0;
        m_free_head_index = -1;

        // Free all entries.
        for (s32 i = 0; i < static_cast<s32>(m_table_size); ++i) {
            m_objects[i] = nullptr;
            m_entry_infos[i].next_free_index = static_cast<s16>(i - 1);
            m_free_head_index = i;
        }

        R_SUCCEED();
    }

    size_t GetTableSize() const {
        return m_table_size;
    }
    size_t GetCount() const {
        return m_count;
    }
    size_t GetMaxCount() const {
        return m_max_count;
    }

    void Finalize(KernelCore& kernel);
    bool Remove(KernelCore& kernel, Handle handle);

    template <typename T = KAutoObject>
    KScopedAutoObject<T> GetObjectWithoutPseudoHandle(KernelCore& kernel, Handle handle) const {
        // Acquire per-core reader slot (no global spinlock contention or dispatch disable).
        ScopedReadLock lk{*this, kernel};

        if constexpr (std::is_same_v<T, KAutoObject>) {
            return {kernel, this->GetObjectImpl(handle)};
        } else {
            if (auto* obj = this->GetObjectImpl(handle); obj != nullptr) [[likely]] {
                return {kernel, obj->DynamicCast<T*>()};
            } else {
                return {kernel, nullptr};
            }
        }
    }

    /// Borrowed lookup: invokes `fn(T*)` while holding the per-core reader slot so `Remove()`
    /// cannot close/destroy the object during `fn`. Avoids `Open()`/`Close()` refcount RMWs.
    /// `fn` must NOT yield, block, or re-enter this KHandleTable.
    template <typename T = KAutoObject, typename Fn>
    bool WithObjectWithoutPseudoHandle(const KernelCore& kernel, Handle handle, Fn&& fn) const {
        ScopedReadLock lk{*this, kernel};
        KAutoObject* const obj = this->GetObjectImpl(handle);
        if (obj == nullptr) [[unlikely]] {
            return false;
        }
        if constexpr (std::is_same_v<T, KAutoObject>) {
            fn(obj);
            return true;
        } else {
            T* const typed = obj->DynamicCast<T*>();
            if (typed == nullptr) [[unlikely]] {
                return false;
            }
            fn(typed);
            return true;
        }
    }

    template <typename T = KAutoObject>
    KScopedAutoObject<T> GetObject(KernelCore& kernel, Handle handle) const {
        // Handle pseudo-handles.
        if constexpr (std::derived_from<KProcess, T>) {
            if (handle == Svc::PseudoHandle::CurrentProcess) {
                auto* const cur_process = GetCurrentProcessPointer(kernel);
                ASSERT(cur_process != nullptr);
                return {kernel, cur_process};
            }
        } else if constexpr (std::derived_from<KThread, T>) {
            if (handle == Svc::PseudoHandle::CurrentThread) {
                auto* const cur_thread = GetCurrentThreadPointer(kernel);
                ASSERT(cur_thread != nullptr);
                return {kernel, cur_thread};
            }
        }
        return this->template GetObjectWithoutPseudoHandle<T>(kernel, handle);
    }

    KScopedAutoObject<KAutoObject> GetObjectForIpcWithoutPseudoHandle(KernelCore& kernel, Handle handle) const {
        ScopedReadLock lk{*this, kernel};
        return {kernel, this->GetObjectImpl(handle)};
    }
    KScopedAutoObject<KAutoObject> GetObjectForIpc(KernelCore& kernel, Handle handle, KThread* cur_thread) const;
    KScopedAutoObject<KAutoObject> GetObjectByIndex(KernelCore& kernel, Handle* out_handle, size_t index) const {
        ScopedReadLock lk{*this, kernel};
        return {kernel, this->GetObjectByIndexImpl(out_handle, index)};
    }

    Result Reserve(KernelCore& kernel, Handle* out_handle);
    void Unreserve(KernelCore& kernel, Handle handle);

    Result Add(KernelCore& kernel, Handle* out_handle, KAutoObject* obj);
    void Register(KernelCore& kernel, Handle handle, KAutoObject* obj);

    template <typename T>
    bool GetMultipleObjects(KernelCore& kernel, T** out, const Handle* handles, size_t num_handles) const {
        // Try to convert and open all the handles.
        size_t num_opened;
        {
            // Acquire per-core reader slot.
            ScopedReadLock lk{*this, kernel};
            for (num_opened = 0; num_opened < num_handles; num_opened++) {
                // Get the current handle.
                const auto cur_handle = handles[num_opened];

                // Get the object for the current handle.
                KAutoObject* cur_object = this->GetObjectImpl(cur_handle);
                if (cur_object == nullptr) [[unlikely]] {
                    break;
                }

                // Cast the current object to the desired type.
                T* cur_thread = cur_object->DynamicCast<T*>();
                if (cur_thread == nullptr) [[unlikely]] {
                    break;
                }

                // Open a reference to the current object.
                cur_thread->Open(kernel);
                out[num_opened] = cur_thread;
            }
        }

        // If we converted every object, succeed.
        if (num_opened == num_handles) [[likely]] {
            return true;
        }

        // If we didn't convert entry object, close the ones we opened.
        for (size_t i = 0; i < num_opened; i++) {
            out[i]->Close(kernel);
        }

        return false;
    }

private:
    static constexpr size_t NumReaderSlots = Core::Hardware::NUM_CPU_CORES + 1;

    static void SpinPause() noexcept {
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
        _mm_pause();
#elif defined(__aarch64__)
        asm volatile("yield");
#endif
    }

    static size_t GetReaderSlotIndex(const KernelCore& kernel) noexcept {
        const u32 host_id = kernel.GetCurrentHostThreadID();
        return host_id < Core::Hardware::NUM_CPU_CORES ? static_cast<size_t>(host_id)
                                                       : Core::Hardware::NUM_CPU_CORES;
    }

    LICHII_COLD_NO_INLINE void WaitForWriter() const noexcept {
        while (m_writer_active.value.load(std::memory_order_relaxed) != 0) {
            SpinPause();
        }
    }

    static void WriterMemoryBarrier() noexcept;

    class ScopedReadLock {
    public:
        ScopedReadLock(const KHandleTable& table, const KernelCore& kernel)
            : m_table{table}, m_slot_idx{GetReaderSlotIndex(kernel)} {
            auto& slot = m_table.m_reader_slots[m_slot_idx].count;
            if (m_slot_idx < Core::Hardware::NUM_CPU_CORES) [[likely]] {
                DEBUG_ASSERT(slot.load(std::memory_order_relaxed) == 0);
                while (true) {
#ifdef _WIN32
                    // Asymmetric RCU reader fast path: compiler barrier paired with
                    // FlushProcessWriteBuffers() in ScopedWriteLock eliminates LOCK XCHG here.
                    // Acquire on m_writer_active pairs with writer's release on unlock.
                    slot.store(1, std::memory_order_relaxed);
                    std::atomic_signal_fence(std::memory_order_seq_cst);
                    if (m_table.m_writer_active.value.load(std::memory_order_acquire) == 0)
                        [[likely]] {
                        break;
                    }
#else
                    slot.store(1, std::memory_order_seq_cst);
                    if (m_table.m_writer_active.value.load(std::memory_order_seq_cst) == 0)
                        [[likely]] {
                        break;
                    }
#endif
                    slot.store(0, std::memory_order_release);
                    m_table.WaitForWriter();
                }
            } else {
                while (true) {
                    slot.fetch_add(1, std::memory_order_seq_cst);
                    if (m_table.m_writer_active.value.load(std::memory_order_seq_cst) == 0)
                        [[likely]] {
                        break;
                    }
                    slot.fetch_sub(1, std::memory_order_release);
                    m_table.WaitForWriter();
                }
            }
        }

        ~ScopedReadLock() {
            auto& slot = m_table.m_reader_slots[m_slot_idx].count;
            if (m_slot_idx < Core::Hardware::NUM_CPU_CORES) [[likely]] {
                slot.store(0, std::memory_order_release);
            } else {
                slot.fetch_sub(1, std::memory_order_release);
            }
        }

        ScopedReadLock(const ScopedReadLock&) = delete;
        ScopedReadLock& operator=(const ScopedReadLock&) = delete;
        ScopedReadLock(ScopedReadLock&&) = delete;
        ScopedReadLock& operator=(ScopedReadLock&&) = delete;

    private:
        const KHandleTable& m_table;
        size_t m_slot_idx;
    };

    class ScopedWriteLock {
    public:
        explicit ScopedWriteLock(const KHandleTable& table) : m_table{table} {
            m_table.m_writer_lock.Lock();
            m_table.m_writer_active.value.store(1, std::memory_order_seq_cst);
#ifdef _WIN32
            // Drain every CPU's store buffer so any reader that stored slot=1 before the IPI is
            // visible below, and any reader after the IPI observes m_writer_active==1.
            WriterMemoryBarrier();
            for (const auto& slot : m_table.m_reader_slots) {
                while (slot.count.load(std::memory_order_acquire) != 0) {
                    SpinPause();
                }
            }
#else
            for (const auto& slot : m_table.m_reader_slots) {
                while (slot.count.load(std::memory_order_seq_cst) != 0) {
                    SpinPause();
                }
            }
#endif
        }

        ~ScopedWriteLock() {
            m_table.m_writer_active.value.store(0, std::memory_order_release);
            m_table.m_writer_lock.Unlock();
        }

        ScopedWriteLock(const ScopedWriteLock&) = delete;
        ScopedWriteLock& operator=(const ScopedWriteLock&) = delete;
        ScopedWriteLock(ScopedWriteLock&&) = delete;
        ScopedWriteLock& operator=(ScopedWriteLock&&) = delete;

    private:
        const KHandleTable& m_table;
    };

    s32 AllocateEntry() {
        ASSERT(m_count < m_table_size);
        const auto index = m_free_head_index;
        m_free_head_index = m_entry_infos[index].GetNextFreeIndex();
        m_max_count = (std::max)(m_max_count, ++m_count);
        return index;
    }

    void FreeEntry(s32 index) {
        ASSERT(m_count > 0);

        m_objects[index] = nullptr;
        m_entry_infos[index].next_free_index = static_cast<s16>(m_free_head_index);

        m_free_head_index = index;

        --m_count;
    }

    u16 AllocateLinearId() {
        const u16 id = m_next_linear_id++;
        if (m_next_linear_id > MaxLinearId) {
            m_next_linear_id = MinLinearId;
        }
        return id;
    }

    bool IsValidHandle(Handle handle) const {
        // Unpack the handle.
        const auto handle_pack = HandlePack(handle);
        const auto raw_value = handle_pack.raw;
        const auto index = handle_pack.index;
        const auto linear_id = handle_pack.linear_id;
        const auto reserved = handle_pack.reserved;
        ASSERT(reserved == 0);

        // Validate our indexing information.
        if (raw_value == 0) [[unlikely]] {
            return false;
        }
        if (linear_id == 0) [[unlikely]] {
            return false;
        }
        if (index >= m_table_size) [[unlikely]] {
            return false;
        }

        // Check that there's an object, and our serial id is correct.
        if (m_objects[index] == nullptr) [[unlikely]] {
            return false;
        }
        if (m_entry_infos[index].GetLinearId() != linear_id) [[unlikely]] {
            return false;
        }

        return true;
    }

    KAutoObject* GetObjectImpl(Handle handle) const {
        // Unpack and validate in one pass.
        const auto handle_pack = HandlePack(handle);
        const auto raw_value = handle_pack.raw;
        const auto index = handle_pack.index;
        const auto linear_id = handle_pack.linear_id;
        const auto reserved = handle_pack.reserved;
        if (reserved != 0 || raw_value == 0 || linear_id == 0 || index >= m_table_size) [[unlikely]] {
            return nullptr;
        }

        KAutoObject* const obj = m_objects[index];
        if (obj == nullptr || m_entry_infos[index].GetLinearId() != linear_id) [[unlikely]] {
            return nullptr;
        }
        return obj;
    }

    KAutoObject* GetObjectByIndexImpl(Handle* out_handle, size_t index) const {
        // Index must be in bounds.
        if (index >= m_table_size) [[unlikely]] {
            return nullptr;
        }

        // Ensure entry has an object.
        if (KAutoObject* obj = m_objects[index]; obj != nullptr) {
            *out_handle = EncodeHandle(static_cast<u16>(index), m_entry_infos[index].GetLinearId());
            return obj;
        } else {
            return nullptr;
        }
    }

private:
    union HandlePack {
        constexpr HandlePack() = default;
        constexpr HandlePack(Handle handle) : raw{static_cast<u32>(handle)} {}

        u32 raw{};
        BitField<0, 15, u32> index;
        BitField<15, 15, u32> linear_id;
        BitField<30, 2, u32> reserved;
    };

    static constexpr Handle EncodeHandle(u16 index, u16 linear_id) {
        HandlePack handle{};
        handle.index.Assign(index);
        handle.linear_id.Assign(linear_id);
        handle.reserved.Assign(0);
        return handle.raw;
    }

private:
    static constexpr u16 MinLinearId = 1;
    static constexpr u16 MaxLinearId = 0x7FFF;

    union EntryInfo {
        u16 linear_id;
        s16 next_free_index;

        constexpr u16 GetLinearId() const {
            return linear_id;
        }
        constexpr s32 GetNextFreeIndex() const {
            return next_free_index;
        }
    };

    // Pad to 64 bytes without alignas(64) so alignof(KHandleTable) and alignof(KProcess) stay
    // unchanged for KSlabHeap<KProcess>.
    struct ReaderSlot {
        std::atomic<u32> count{0};
        std::array<u8, 64 - sizeof(std::atomic<u32>)> pad{};
    };
    static_assert(sizeof(ReaderSlot) == 64);
    static_assert(alignof(ReaderSlot) == alignof(std::atomic<u32>));

    struct WriterActiveCell {
        std::atomic<u32> value{0};
        std::array<u8, 64 - sizeof(std::atomic<u32>)> pad{};
    };
    static_assert(sizeof(WriterActiveCell) == 64);
    static_assert(alignof(WriterActiveCell) == alignof(std::atomic<u32>));

private:
    std::array<EntryInfo, MaxTableSize> m_entry_infos{};
    std::array<KAutoObject*, MaxTableSize> m_objects{};
    std::array<u8, 64> m_pad_before_reader_slots{};
    mutable std::array<ReaderSlot, NumReaderSlots> m_reader_slots{};
    mutable WriterActiveCell m_writer_active{};
    mutable KSpinLock m_writer_lock{};
    s32 m_free_head_index{};
    u16 m_table_size{};
    u16 m_max_count{};
    u16 m_next_linear_id{};
    u16 m_count{};
};

} // namespace Kernel
