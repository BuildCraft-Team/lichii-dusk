// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#include <atomic>
#include <thread>
#include <utility>

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#include "common/assert.h"
#include "common/fiber.h"

#include <boost/context/detail/fcontext.hpp>

namespace Common {

#ifdef __OPENORBIS__
constexpr size_t DEFAULT_STACK_SIZE = 128 * 4096;
#else
constexpr size_t DEFAULT_STACK_SIZE = 512 * 4096;
#endif
constexpr u32 CANARY_VALUE = 0xDEADBEEF;

struct Fiber::FiberImpl {
    FiberImpl() {}

    void LockGuard() noexcept {
        if (!guard_locked.exchange(true, std::memory_order_acquire)) [[likely]] {
            return;
        }
        u32 spins = 0;
        while (true) {
            while (guard_locked.load(std::memory_order_relaxed)) {
                if (spins < 64) {
                    ++spins;
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
                    _mm_pause();
#elif defined(__aarch64__)
                    asm volatile("yield");
#endif
                } else {
                    std::this_thread::yield();
                }
            }
            if (!guard_locked.exchange(true, std::memory_order_acquire)) {
                return;
            }
        }
    }

    bool TryLockGuard() noexcept {
        return !guard_locked.load(std::memory_order_relaxed) &&
               !guard_locked.exchange(true, std::memory_order_acquire);
    }

    void UnlockGuard() noexcept {
        guard_locked.store(false, std::memory_order_release);
    }

    u32 canary_1 = CANARY_VALUE;
    // Left uninitialized: the host gives a stack's pages memory only as they are used. Zero-filled
    // std::arrays (and a second stack nothing switched to) made every fiber, one per guest thread,
    // hold 4 MiB: ~750 MiB for title 1's ~190 threads.
    std::unique_ptr<u8[]> stack;
    u32 canary_2 = CANARY_VALUE;

    boost::context::detail::fcontext_t context{};
    boost::context::detail::fcontext_t rewind_context{};

    std::atomic<bool> guard_locked{false};
    std::function<void()> entry_point;
    std::function<void()> rewind_point;
    std::shared_ptr<Fiber> previous_fiber;
    Fiber* previous_fiber_raw = nullptr;

    u8* stack_limit = nullptr;
    bool is_thread_fiber = false;
    bool released = false;
};

namespace {
template <typename UnlockFn>
inline void FinishTransfer(Fiber& resumed, boost::context::detail::fcontext_t prev_fctx,
                           std::shared_ptr<Fiber>& prev_sp_slot, Fiber*& prev_raw_slot,
                           UnlockFn&& unlock_prev) noexcept {
    if (auto prev_sp = std::move(prev_sp_slot)) [[unlikely]] {
        unlock_prev(*prev_sp, prev_fctx);
    } else {
        Fiber* const prev = std::exchange(prev_raw_slot, nullptr);
        ASSERT(prev != nullptr);
        unlock_prev(*prev, prev_fctx);
    }
    (void)resumed;
}
} // namespace

void Fiber::SetRewindPoint(std::function<void()>&& rewind_func) {
    impl->rewind_point = std::move(rewind_func);
}

Fiber::Fiber(std::function<void()>&& entry_point_func) : impl{std::make_unique<FiberImpl>()} {
    impl->entry_point = std::move(entry_point_func);
    impl->stack.reset(new u8[DEFAULT_STACK_SIZE]);
    impl->stack_limit = impl->stack.get();
    u8* stack_base = impl->stack_limit + DEFAULT_STACK_SIZE;
    impl->context = boost::context::detail::make_fcontext(stack_base, DEFAULT_STACK_SIZE, [](boost::context::detail::transfer_t transfer) -> void {
        auto* fiber = static_cast<Fiber*>(transfer.data);
        ASSERT(fiber && fiber->impl);
        ASSERT(fiber->impl->canary_1 == CANARY_VALUE);
        ASSERT(fiber->impl->canary_2 == CANARY_VALUE);
        FinishTransfer(*fiber, transfer.fctx, fiber->impl->previous_fiber,
                       fiber->impl->previous_fiber_raw,
                       [](Fiber& prev, boost::context::detail::fcontext_t fctx) noexcept {
                           ASSERT(prev.impl);
                           prev.impl->context = fctx;
                           prev.impl->UnlockGuard();
                       });
        fiber->impl->entry_point();
        UNREACHABLE();
    });
}

Fiber::Fiber() : impl{std::make_unique<FiberImpl>()} {}

Fiber::~Fiber() {
    if (!impl->released) {
        // Make sure the Fiber is not being used
        const bool locked = impl->TryLockGuard();
        ASSERT_MSG(locked, "Destroying a fiber that's still running");
        if (locked) {
            impl->UnlockGuard();
        }
    }
}

void Fiber::Exit() {
    ASSERT_MSG(impl->is_thread_fiber, "Exiting non main thread fiber");
    if (impl->is_thread_fiber) {
        impl->UnlockGuard();
        impl->released = true;
    }
}

void Fiber::YieldTo(std::weak_ptr<Fiber> weak_from, Fiber& to) {
    to.impl->LockGuard();
    to.impl->previous_fiber = weak_from.lock();
    to.impl->previous_fiber_raw = nullptr;

    const auto transfer = boost::context::detail::jump_fcontext(to.impl->context, &to);
    // "from" might no longer be valid if the thread was killed
    if (auto from = weak_from.lock()) {
        FinishTransfer(*from, transfer.fctx, from->impl->previous_fiber,
                       from->impl->previous_fiber_raw,
                       [](Fiber& prev, boost::context::detail::fcontext_t fctx) noexcept {
                           ASSERT(prev.impl);
                           prev.impl->context = fctx;
                           prev.impl->UnlockGuard();
                       });
    }
}

void Fiber::YieldToFast(Fiber& from, Fiber& to) noexcept {
    to.impl->LockGuard();
    DEBUG_ASSERT(to.impl->previous_fiber == nullptr);
    to.impl->previous_fiber_raw = &from;

    const auto transfer = boost::context::detail::jump_fcontext(to.impl->context, &to);
    FinishTransfer(from, transfer.fctx, from.impl->previous_fiber, from.impl->previous_fiber_raw,
                   [](Fiber& prev, boost::context::detail::fcontext_t fctx) noexcept {
                       DEBUG_ASSERT(prev.impl);
                       prev.impl->context = fctx;
                       prev.impl->UnlockGuard();
                   });
}

std::shared_ptr<Fiber> Fiber::ThreadToFiber() {
    std::shared_ptr<Fiber> fiber = std::shared_ptr<Fiber>{new Fiber()};
    fiber->impl->LockGuard();
    fiber->impl->is_thread_fiber = true;
    return fiber;
}

} // namespace Common
