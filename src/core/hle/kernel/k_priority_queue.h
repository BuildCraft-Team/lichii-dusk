// SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <bit>
#include <bitset>
#include <concepts>
#include <cstddef>
#include <type_traits>

#include "common/alignment.h"
#include "common/assert.h"
#include "common/common_types.h"

namespace Kernel {

class KThread;

template <typename T>
concept KPriorityQueueAffinityMask = !
std::is_reference_v<T>&& requires(T& t) {
                             { t.GetAffinityMask() } -> std::convertible_to<u64>;
                             { t.SetAffinityMask(0) };

                             { t.GetAffinity(0) } -> std::same_as<bool>;
                             { t.SetAffinity(0, false) };
                             { t.SetAll() };
                         };

template <typename T>
concept KPriorityQueueMember = !
std::is_reference_v<T>&& requires(T& t) {
                             { typename T::QueueEntry() };
                             { (typename T::QueueEntry()).Initialize() };
                             { (typename T::QueueEntry()).SetPrev(std::addressof(t)) };
                             { (typename T::QueueEntry()).SetNext(std::addressof(t)) };
                             { (typename T::QueueEntry()).GetNext() } -> std::same_as<T*>;
                             { (typename T::QueueEntry()).GetPrev() } -> std::same_as<T*>;
                             {
                                 t.GetPriorityQueueEntry(0)
                                 } -> std::same_as<typename T::QueueEntry&>;

                             { t.GetAffinityMask() };
                             {
                                 std::remove_cvref_t<decltype(t.GetAffinityMask())>()
                                 } -> KPriorityQueueAffinityMask;

                             { t.GetActiveCore() } -> std::convertible_to<s32>;
                             { t.GetPriority() } -> std::convertible_to<s32>;
                             { t.IsDummyThread() } -> std::convertible_to<bool>;
                         };

template <typename Member, size_t NumCores_, int LowestPriority, int HighestPriority>
    requires KPriorityQueueMember<Member>
class KPriorityQueue {
public:
    using AffinityMaskType = std::remove_cv_t<
        std::remove_reference_t<decltype(std::declval<Member>().GetAffinityMask())>>;

    static_assert(LowestPriority >= 0);
    static_assert(HighestPriority >= 0);
    static_assert(LowestPriority >= HighestPriority);
    static constexpr size_t NumPriority = LowestPriority - HighestPriority + 1;
    static constexpr size_t NumCores = NumCores_;

    static constexpr bool IsValidCore(s32 core) {
        return 0 <= core && core < static_cast<s32>(NumCores);
    }

    static constexpr bool IsValidPriority(s32 priority) {
        return HighestPriority <= priority && priority <= LowestPriority + 1;
    }

private:
    using Entry = typename Member::QueueEntry;

public:
    class KPerCoreQueue {
    private:
        std::array<Entry, NumCores> m_root{};

    public:
        constexpr KPerCoreQueue() {
            for (auto& per_core_root : m_root) {
                per_core_root.Initialize();
            }
        }

        constexpr bool PushBack(s32 core, Member* member) {
            // Get the entry associated with the member.
            Entry& member_entry = member->GetPriorityQueueEntry(core);

            // Get the entry associated with the end of the queue.
            Member* tail = m_root[core].GetPrev();
            Entry& tail_entry =
                (tail != nullptr) ? tail->GetPriorityQueueEntry(core) : m_root[core];

            // Link the entries.
            member_entry.SetPrev(tail);
            member_entry.SetNext(nullptr);
            tail_entry.SetNext(member);
            m_root[core].SetPrev(member);

            return tail == nullptr;
        }

        constexpr bool PushFront(s32 core, Member* member) {
            // Get the entry associated with the member.
            Entry& member_entry = member->GetPriorityQueueEntry(core);

            // Get the entry associated with the front of the queue.
            Member* head = m_root[core].GetNext();
            Entry& head_entry =
                (head != nullptr) ? head->GetPriorityQueueEntry(core) : m_root[core];

            // Link the entries.
            member_entry.SetPrev(nullptr);
            member_entry.SetNext(head);
            head_entry.SetPrev(member);
            m_root[core].SetNext(member);

            return (head == nullptr);
        }

        constexpr bool Remove(s32 core, Member* member) {
            // Get the entry associated with the member.
            Entry& member_entry = member->GetPriorityQueueEntry(core);

            // Get the entries associated with next and prev.
            Member* prev = member_entry.GetPrev();
            Member* next = member_entry.GetNext();
            Entry& prev_entry =
                (prev != nullptr) ? prev->GetPriorityQueueEntry(core) : m_root[core];
            Entry& next_entry =
                (next != nullptr) ? next->GetPriorityQueueEntry(core) : m_root[core];

            // Unlink.
            prev_entry.SetNext(next);
            next_entry.SetPrev(prev);

            return (this->GetFront(core) == nullptr);
        }

        constexpr Member* GetFront(s32 core) const {
            return m_root[core].GetNext();
        }
    };

    class KPriorityQueueImpl {
    public:
        constexpr KPriorityQueueImpl() {
            for (auto& core_queues : m_queues) {
                for (auto& root : core_queues) {
                    root.Initialize();
                }
            }
        }

        constexpr void PushBack(s32 priority, s32 core, Member* member) {
            DEBUG_ASSERT(IsValidCore(core));
            DEBUG_ASSERT(IsValidPriority(priority));

            if (priority > LowestPriority) {
                return;
            }

            PushBackUnchecked(priority, core, member);
        }

        constexpr void PushFront(s32 priority, s32 core, Member* member) {
            DEBUG_ASSERT(IsValidCore(core));
            DEBUG_ASSERT(IsValidPriority(priority));

            if (priority > LowestPriority) {
                return;
            }

            PushFrontUnchecked(priority, core, member);
        }

        constexpr void Remove(s32 priority, s32 core, Member* member) {
            DEBUG_ASSERT(IsValidCore(core));
            DEBUG_ASSERT(IsValidPriority(priority));

            if (priority > LowestPriority) {
                return;
            }

            RemoveUnchecked(priority, core, member);
        }

#if defined(__GNUC__) || defined(__clang__)
        __attribute__((always_inline))
#elif defined(_MSC_VER)
        __forceinline
#endif
        constexpr void PushBackUnchecked(s32 priority, s32 core, Member* member) {
            DEBUG_ASSERT(IsValidCore(core));
            DEBUG_ASSERT(HighestPriority <= priority && priority <= LowestPriority);

            if (PushBackEntry(m_queues[core][priority], core, member)) [[likely]] {
                SetPriorityBit(m_available_priorities[core], static_cast<size_t>(priority));
            }
        }

#if defined(__GNUC__) || defined(__clang__)
        __attribute__((always_inline))
#elif defined(_MSC_VER)
        __forceinline
#endif
        constexpr void PushFrontUnchecked(s32 priority, s32 core, Member* member) {
            DEBUG_ASSERT(IsValidCore(core));
            DEBUG_ASSERT(HighestPriority <= priority && priority <= LowestPriority);

            if (PushFrontEntry(m_queues[core][priority], core, member)) [[likely]] {
                SetPriorityBit(m_available_priorities[core], static_cast<size_t>(priority));
            }
        }

#if defined(__GNUC__) || defined(__clang__)
        __attribute__((always_inline))
#elif defined(_MSC_VER)
        __forceinline
#endif
        constexpr void RemoveUnchecked(s32 priority, s32 core, Member* member) {
            DEBUG_ASSERT(IsValidCore(core));
            DEBUG_ASSERT(HighestPriority <= priority && priority <= LowestPriority);

            if (RemoveEntry(m_queues[core][priority], core, member)) [[likely]] {
                ResetPriorityBit(m_available_priorities[core], static_cast<size_t>(priority));
            }
        }

        constexpr Member* GetFront(s32 core) const {
            DEBUG_ASSERT(IsValidCore(core));

            const s32 priority = static_cast<s32>(GetFirstSet(m_available_priorities[core]));
            if (priority <= LowestPriority) {
                return m_queues[core][priority].GetNext();
            } else {
                return nullptr;
            }
        }

        constexpr Member* GetFront(s32 priority, s32 core) const {
            DEBUG_ASSERT(IsValidCore(core));
            DEBUG_ASSERT(IsValidPriority(priority));

            if (priority <= LowestPriority) {
                return m_queues[core][priority].GetNext();
            } else {
                return nullptr;
            }
        }

        constexpr Member* GetNext(s32 core, const Member* member) const {
            DEBUG_ASSERT(IsValidCore(core));

            Member* next = member->GetPriorityQueueEntry(core).GetNext();
            if (next == nullptr) {
                const s32 priority = static_cast<s32>(
                    GetNextSet(m_available_priorities[core], static_cast<size_t>(member->GetPriority())));
                if (priority <= LowestPriority) {
                    next = m_queues[core][priority].GetNext();
                }
            }
            return next;
        }

        constexpr void MoveToFront(s32 priority, s32 core, Member* member) {
            DEBUG_ASSERT(IsValidCore(core));
            DEBUG_ASSERT(IsValidPriority(priority));

            if (priority <= LowestPriority) {
                Entry& root = m_queues[core][priority];
                RemoveEntry(root, core, member);
                PushFrontEntry(root, core, member);
            }
        }

        constexpr Member* MoveToBack(s32 priority, s32 core, Member* member) {
            DEBUG_ASSERT(IsValidCore(core));
            DEBUG_ASSERT(IsValidPriority(priority));

            if (priority <= LowestPriority) {
                Entry& root = m_queues[core][priority];
                RemoveEntry(root, core, member);
                PushBackEntry(root, core, member);
                return root.GetNext();
            } else {
                return nullptr;
            }
        }

    private:
        static constexpr bool PushBackEntry(Entry& root, s32 core, Member* member) {
            Entry& member_entry = member->GetPriorityQueueEntry(core);
            Member* const tail = root.GetPrev();
            if (tail == nullptr) [[likely]] {
                member_entry.Initialize();
                root.SetNext(member);
                root.SetPrev(member);
                return true;
            }

            member_entry.SetPrev(tail);
            member_entry.SetNext(nullptr);
            tail->GetPriorityQueueEntry(core).SetNext(member);
            root.SetPrev(member);

            return false;
        }

        static constexpr bool PushFrontEntry(Entry& root, s32 core, Member* member) {
            Entry& member_entry = member->GetPriorityQueueEntry(core);
            Member* const head = root.GetNext();
            if (head == nullptr) [[likely]] {
                member_entry.Initialize();
                root.SetPrev(member);
                root.SetNext(member);
                return true;
            }

            member_entry.SetPrev(nullptr);
            member_entry.SetNext(head);
            head->GetPriorityQueueEntry(core).SetPrev(member);
            root.SetNext(member);

            return false;
        }

        static constexpr bool RemoveEntry(Entry& root, s32 core, Member* member) {
            Entry& member_entry = member->GetPriorityQueueEntry(core);
            Member* const prev = member_entry.GetPrev();
            Member* const next = member_entry.GetNext();
            if (prev == nullptr && next == nullptr) [[likely]] {
                root.Initialize();
                return true;
            }
            Entry& prev_entry = (prev != nullptr) ? prev->GetPriorityQueueEntry(core) : root;
            Entry& next_entry = (next != nullptr) ? next->GetPriorityQueueEntry(core) : root;

            prev_entry.SetNext(next);
            next_entry.SetPrev(prev);

            return root.GetNext() == nullptr;
        }

        static constexpr bool UseFastMask = NumPriority <= 64;
        using PriorityMaskType = std::conditional_t<UseFastMask, u64, std::bitset<NumPriority>>;

        static constexpr void SetPriorityBit(PriorityMaskType& mask, size_t priority) noexcept {
            if constexpr (UseFastMask) {
                mask |= (UINT64_C(1) << priority);
            } else {
                mask.set(priority);
            }
        }

        static constexpr void ResetPriorityBit(PriorityMaskType& mask, size_t priority) noexcept {
            if constexpr (UseFastMask) {
                mask &= ~(UINT64_C(1) << priority);
            } else {
                mask.reset(priority);
            }
        }

        static constexpr size_t GetFirstSet(const PriorityMaskType& mask) noexcept {
            if constexpr (UseFastMask) {
                return mask != 0 ? static_cast<size_t>(std::countr_zero(mask)) : NumPriority;
            } else {
                for (size_t i = 0; i < mask.size(); i++) {
                    if (mask[i]) {
                        return i;
                    }
                }
                return mask.size();
            }
        }

        static constexpr size_t GetNextSet(const PriorityMaskType& mask, size_t n) noexcept {
            const size_t first = n + 1;
            if (first >= NumPriority) {
                return NumPriority;
            }
            if constexpr (UseFastMask) {
                const u64 remaining = mask >> first;
                return remaining != 0 ? first + static_cast<size_t>(std::countr_zero(remaining))
                                      : NumPriority;
            } else {
                for (size_t i = first; i < mask.size(); i++) {
                    if (mask[i]) {
                        return i;
                    }
                }
                return mask.size();
            }
        }

        std::array<PriorityMaskType, NumCores> m_available_priorities{};
        std::array<std::array<Entry, NumPriority>, NumCores> m_queues{};
    };

private:
    KPriorityQueueImpl m_scheduled_queue;
    KPriorityQueueImpl m_suggested_queue;
    std::array<u32, NumCores> m_scheduled_counts{};
    u64 m_multi_runnable_mask{0};
    u32 m_unassigned_count{0};

private:
    constexpr void IncrementScheduledCount(s32 core) noexcept {
        if (core >= 0) [[likely]] {
            DEBUG_ASSERT(IsValidCore(core));
            if (++m_scheduled_counts[static_cast<size_t>(core)] == 2) {
                m_multi_runnable_mask |= (UINT64_C(1) << core);
            }
        } else {
            ++m_unassigned_count;
        }
    }

    constexpr void DecrementScheduledCount(s32 core) noexcept {
        if (core >= 0) [[likely]] {
            DEBUG_ASSERT(IsValidCore(core));
            DEBUG_ASSERT(m_scheduled_counts[static_cast<size_t>(core)] > 0);
            if (--m_scheduled_counts[static_cast<size_t>(core)] == 1) {
                m_multi_runnable_mask &= ~(UINT64_C(1) << core);
            }
        } else {
            DEBUG_ASSERT(m_unassigned_count > 0);
            --m_unassigned_count;
        }
    }

    static constexpr void ClearAffinityBit(u64& affinity, s32 core) {
        affinity &= ~(UINT64_C(1) << core);
    }

    static constexpr s32 GetNextCore(u64& affinity) {
        const s32 core = std::countr_zero(affinity);
        ClearAffinityBit(affinity, core);
        return core;
    }

    constexpr void PushBack(s32 priority, Member* member) {
        DEBUG_ASSERT(IsValidPriority(priority));
        if (priority > LowestPriority) [[unlikely]] {
            return;
        }

        // Push onto the scheduled queue for its core, if we can.
        u64 affinity = member->GetAffinityMask().GetAffinityMask();
        const s32 core = member->GetActiveCore();
        if (core >= 0) [[likely]] {
            m_scheduled_queue.PushBackUnchecked(priority, core, member);
            ClearAffinityBit(affinity, core);
        }
        IncrementScheduledCount(core);

        // And suggest the thread for all other cores.
        while (affinity) {
            m_suggested_queue.PushBackUnchecked(priority, GetNextCore(affinity), member);
        }
    }

    constexpr void PushFront(s32 priority, Member* member) {
        DEBUG_ASSERT(IsValidPriority(priority));
        if (priority > LowestPriority) [[unlikely]] {
            return;
        }

        // Push onto the scheduled queue for its core, if we can.
        u64 affinity = member->GetAffinityMask().GetAffinityMask();
        const s32 core = member->GetActiveCore();
        if (core >= 0) [[likely]] {
            m_scheduled_queue.PushFrontUnchecked(priority, core, member);
            ClearAffinityBit(affinity, core);
        }
        IncrementScheduledCount(core);

        // And suggest the thread for all other cores.
        // Note: Nintendo pushes onto the back of the suggested queue, not the front.
        while (affinity) {
            m_suggested_queue.PushBackUnchecked(priority, GetNextCore(affinity), member);
        }
    }

    constexpr void Remove(s32 priority, Member* member) {
        DEBUG_ASSERT(IsValidPriority(priority));
        if (priority > LowestPriority) [[unlikely]] {
            return;
        }

        // Remove from the scheduled queue for its core.
        u64 affinity = member->GetAffinityMask().GetAffinityMask();
        const s32 core = member->GetActiveCore();
        if (core >= 0) [[likely]] {
            m_scheduled_queue.RemoveUnchecked(priority, core, member);
            ClearAffinityBit(affinity, core);
        }
        DecrementScheduledCount(core);

        // Remove from the suggested queue for all other cores.
        while (affinity) {
            m_suggested_queue.RemoveUnchecked(priority, GetNextCore(affinity), member);
        }
    }

public:
    constexpr KPriorityQueue() = default;

    // Runnable-count getters for O(1) Pass-2 migration short-circuiting.
    constexpr u64 GetMultiRunnableMask() const noexcept {
        return m_multi_runnable_mask;
    }

    constexpr u32 GetUnassignedCount() const noexcept {
        return m_unassigned_count;
    }

    constexpr u32 GetScheduledCount(s32 core) const noexcept {
        DEBUG_ASSERT(IsValidCore(core));
        return m_scheduled_counts[static_cast<size_t>(core)];
    }

    // Getters.
    constexpr Member* GetScheduledFront(s32 core) const {
        return m_scheduled_queue.GetFront(core);
    }

    constexpr Member* GetScheduledFront(s32 core, s32 priority) const {
        return m_scheduled_queue.GetFront(priority, core);
    }

    constexpr Member* GetSuggestedFront(s32 core) const {
        return m_suggested_queue.GetFront(core);
    }

    constexpr Member* GetSuggestedFront(s32 core, s32 priority) const {
        return m_suggested_queue.GetFront(priority, core);
    }

    constexpr Member* GetScheduledNext(s32 core, const Member* member) const {
        return m_scheduled_queue.GetNext(core, member);
    }

    constexpr Member* GetSuggestedNext(s32 core, const Member* member) const {
        return m_suggested_queue.GetNext(core, member);
    }

    constexpr Member* GetSamePriorityNext(s32 core, const Member* member) const {
        return member->GetPriorityQueueEntry(core).GetNext();
    }

    // Mutators.
    constexpr void PushBack(Member* member) {
        // This is for host (dummy) threads that we do not want to enter the priority queue.
        if (member->IsDummyThread()) {
            return;
        }

        this->PushBack(member->GetPriority(), member);
    }

    constexpr void Remove(Member* member) {
        // This is for host (dummy) threads that we do not want to enter the priority queue.
        if (member->IsDummyThread()) {
            return;
        }

        this->Remove(member->GetPriority(), member);
    }

    constexpr void MoveToScheduledFront(Member* member) {
        // This is for host (dummy) threads that we do not want to enter the priority queue.
        if (member->IsDummyThread()) {
            return;
        }

        m_scheduled_queue.MoveToFront(member->GetPriority(), member->GetActiveCore(), member);
    }

    constexpr KThread* MoveToScheduledBack(Member* member) {
        // This is for host (dummy) threads that we do not want to enter the priority queue.
        if (member->IsDummyThread()) {
            return {};
        }

        return m_scheduled_queue.MoveToBack(member->GetPriority(), member->GetActiveCore(), member);
    }

    // First class fancy operations.
    constexpr void ChangePriority(s32 prev_priority, bool is_running, Member* member) {
        // This is for host (dummy) threads that we do not want to enter the priority queue.
        if (member->IsDummyThread()) {
            return;
        }

        DEBUG_ASSERT(IsValidPriority(prev_priority));

        // Remove the member from the queues.
        const s32 new_priority = member->GetPriority();
        this->Remove(prev_priority, member);

        // And enqueue. If the member is running, we want to keep it running.
        if (is_running) {
            this->PushFront(new_priority, member);
        } else {
            this->PushBack(new_priority, member);
        }
    }

    constexpr void ChangeAffinityMask(s32 prev_core, const AffinityMaskType& prev_affinity,
                                      Member* member) {
        // This is for host (dummy) threads that we do not want to enter the priority queue.
        if (member->IsDummyThread()) {
            return;
        }

        // Get the new information.
        const s32 priority = member->GetPriority();
        if (priority > LowestPriority) [[unlikely]] {
            return;
        }
        const AffinityMaskType& new_affinity = member->GetAffinityMask();
        const s32 new_core = member->GetActiveCore();

        // Remove the member from all queues it was in before.
        for (s32 core = 0; core < static_cast<s32>(NumCores); core++) {
            if (prev_affinity.GetAffinity(core)) {
                if (core == prev_core) {
                    m_scheduled_queue.RemoveUnchecked(priority, core, member);
                } else {
                    m_suggested_queue.RemoveUnchecked(priority, core, member);
                }
            }
        }

        // And add the member to all queues it should be in now.
        for (s32 core = 0; core < static_cast<s32>(NumCores); core++) {
            if (new_affinity.GetAffinity(core)) {
                if (core == new_core) {
                    m_scheduled_queue.PushBackUnchecked(priority, core, member);
                } else {
                    m_suggested_queue.PushBackUnchecked(priority, core, member);
                }
            }
        }

        if (prev_core != new_core) {
            DecrementScheduledCount(prev_core);
            IncrementScheduledCount(new_core);
        }
    }

    constexpr void ChangeCore(s32 prev_core, Member* member, bool to_front = false) {
        // This is for host (dummy) threads that we do not want to enter the priority queue.
        if (member->IsDummyThread()) {
            return;
        }

        // Get the new information.
        const s32 new_core = member->GetActiveCore();
        const s32 priority = member->GetPriority();
        if (priority > LowestPriority) [[unlikely]] {
            return;
        }

        // We don't need to do anything if the core is the same.
        if (prev_core != new_core) {
            // Remove from the scheduled queue for the previous core.
            if (prev_core >= 0) {
                m_scheduled_queue.RemoveUnchecked(priority, prev_core, member);
            }
            DecrementScheduledCount(prev_core);

            // Remove from the suggested queue and add to the scheduled queue for the new core.
            if (new_core >= 0) {
                m_suggested_queue.RemoveUnchecked(priority, new_core, member);
                if (to_front) {
                    m_scheduled_queue.PushFrontUnchecked(priority, new_core, member);
                } else {
                    m_scheduled_queue.PushBackUnchecked(priority, new_core, member);
                }
            }
            IncrementScheduledCount(new_core);

            // Add to the suggested queue for the previous core.
            if (prev_core >= 0) {
                m_suggested_queue.PushBackUnchecked(priority, prev_core, member);
            }
        }
    }
};

} // namespace Kernel
