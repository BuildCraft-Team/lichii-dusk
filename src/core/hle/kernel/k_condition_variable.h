// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>

#include "common/assert.h"

#include "core/hle/kernel/k_scheduler.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/k_typed_address.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/result.h"

namespace Core {
class System;
}

namespace Kernel {

class KConditionVariable {
public:
    using ThreadTree = typename KThread::ConditionVariableThreadTreeType;

    explicit KConditionVariable(Core::System& system);
    ~KConditionVariable();

    // Arbitration.
    static Result SignalToAddress(KernelCore& kernel, KProcessAddress addr);
    static Result WaitForAddress(KernelCore& kernel, Handle handle, KProcessAddress addr, u32 value);
    static bool SignalToAddressInJit(KernelCore& kernel, KProcessAddress addr, Result& out_result,
                                     bool& out_needs_resched);
    static bool SignalToAddressInJit(KernelCore& kernel, KThread* owner_thread,
                                     KScheduler* cur_scheduler, KProcessAddress addr,
                                     Result& out_result, bool& out_needs_resched);

    // Condition variable.
    void Signal(u64 cv_key, s32 count);
    bool SignalInJit(KernelCore& kernel, u64 cv_key, s32 count, bool& out_needs_resched);
    bool SignalInJit(KernelCore& kernel, KThread* cur_thread, KScheduler* cur_scheduler, u64 cv_key,
                     s32 count, bool& out_needs_resched);
    Result Wait(KProcessAddress addr, u64 key, u32 value, s64 timeout);

private:
    static constexpr size_t NumBuckets = 128;
    static constexpr size_t BucketIndex(u64 cv_key) noexcept {
        return static_cast<size_t>(((cv_key >> 2) ^ (cv_key >> 10)) & (NumBuckets - 1));
    }

    void SignalImpl(KernelCore& kernel, KProcess& cur_process, KThread* cur_thread, KThread* thread,
                    u64& last_lock_addr, u32*& last_lock_cell);

private:
    Core::System& m_system;
    bool m_ignore_global_monitor{true};
    std::array<ThreadTree, NumBuckets> m_buckets{};
};

inline void BeforeUpdatePriority(KernelCore& kernel, KConditionVariable::ThreadTree* tree,
                                 KThread* thread) {
    DEBUG_ASSERT(KScheduler::IsSchedulerLockedByCurrentThread(kernel));

    tree->erase(tree->iterator_to(*thread));
}

inline void AfterUpdatePriority(KernelCore& kernel, KConditionVariable::ThreadTree* tree,
                                KThread* thread) {
    DEBUG_ASSERT(KScheduler::IsSchedulerLockedByCurrentThread(kernel));

    tree->insert(*thread);
}

} // namespace Kernel
