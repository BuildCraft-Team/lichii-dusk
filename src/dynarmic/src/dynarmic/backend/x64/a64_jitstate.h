// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>

#include "common/common_types.h"

#include "dynarmic/backend/x64/abi.h"
#include "dynarmic/backend/x64/nzcv_util.h"
#include "dynarmic/backend/x64/stack_layout.h"
#include "dynarmic/frontend/A64/a64_location_descriptor.h"

namespace Dynarmic::Backend::X64 {

class BlockOfCode;

#ifdef _MSC_VER
#    pragma warning(push)
#    pragma warning(disable : 4324)  // Structure was padded due to alignment specifier
#endif

/// UserConfig::host_call_return: per guest call, the host return address, the location descriptor
/// of the guest return address and the callee's shadow space.
constexpr size_t HostCallFrameSize = 16 + ABI_SHADOW_SPACE;
/// Guest call depth kept on the host stack; a deeper call drops all frames.
constexpr size_t HostCallMaxDepth = 512;

struct A64JitState {
    using ProgramCounterType = u64;

    /// ABI_JIT_PTR (r15) points to `&jit_state + JIT_STATE_BIAS` so signed x86-64 disp8
    /// ([-128, +127]) covers both the hot 128B scalar block [0..127] and reg[0..15] [128..248].
    static constexpr s32 JIT_STATE_BIAS = 128;

    static constexpr s32 JitOff(size_t off) noexcept {
        return static_cast<s32>(off) - JIT_STATE_BIAS;
    }

    A64JitState() { ResetRSB(); }

    // Exclusive state stuff
    static constexpr u64 RESERVATION_GRANULE_MASK = 0xFFFF'FFFF'FFFF'FFF0ull;
    // Return stack buffer
    static constexpr size_t RSB_SIZE = 32;  // MUST be a power of 2. UserConfig::rsb_size picks how many are used.
    static constexpr size_t RSB_PTR_MASK = RSB_SIZE - 1;

    // Hot scalar JIT state packed into offsets 0..127 -> [r15 - 128 .. r15 - 1] (1-byte disp8!).
    u64 sp = 0;                                      //   0 -> -128 (8B)
    u64 pc = 0;                                      //   8 -> -120 (8B)
    u64 host_stack_base = 0;                         //  16 -> -112 (8B) rsp with no guest call frames
    u64 host_stack_limit = 0;                        //  24 -> -104 (8B) a call below this drops all frames
    u64 tpidrro_el0 = 0;                             //  32 ->  -96 (8B)
    u64 tpidr_el0 = 0;                               //  40 ->  -88 (8B)
    u64 fpcr_location_bits = 0;                      //  48 ->  -80 (8B)
    u64 pc_mask = A64::LocationDescriptor::pc_mask;  //  56 ->  -72 (8B)
    u64 cntpct_rdtsc_factor = 0;                     //  64 ->  -64 (8B)
    u64 last_cntpct = 0;                             //  72 ->  -56 (8B)
    u64 fast_dispatch_table_ptr = 0;                 //  80 ->  -48 (8B)
    u64 page_table_pointer_mask = 0;                 //  88 ->  -40 (8B)
    u8* entered_kernel_ptr = nullptr;                //  96 ->  -32 (8B)
    volatile u32 halt_reason = 0;                    // 104 ->  -24 (4B)
    u32 cpsr_nzcv = 0;                               // 108 ->  -20 (4B)
    u32 cntpct_tight_streak = 0;                     // 112 ->  -16 (4B)
    u32 guest_MXCSR = 0x00001f80;                    // 116 ->  -12 (4B)
    u32 asimd_MXCSR = 0x00009fc0;                    // 120 ->   -8 (4B)
    u8 check_bit = 0;                                // 124 ->   -4 (1B)
    u8 exclusive_state = 0;                          // 125 ->   -3 (1B)
    u16 _pad_hot = 0;                                // 126 ->   -2 (2B)

    // Offset 128 -> [r15 + 0 .. r15 + 120] for reg[0..15] (disp8 / zero disp for reg[0]!),
    // kept contiguous for RegistersData().
    std::array<u64, 31> reg{};

    u32 fpsr_exc = 0;
    u32 fpsr_qc = 0;
    u32 fpcr = 0;
    u32 rsb_ptr = 0;

    alignas(16) std::array<u64, 64> vec{};  // Extension registers.

    std::array<u64, RSB_SIZE> rsb_location_descriptors;
    std::array<u64, RSB_SIZE> rsb_codeptrs;

    // UserConfig::host_call_return: the register allocator's spill slots live here instead of on
    // the host stack, whose depth then follows the guest's calls.
    alignas(16) std::array<std::array<u64, 2>, SpillCount> spill{};
    u64 exclusive_address = 0;
    alignas(16) std::array<u64, 2> exclusive_value{};

    u32 GetPstate() const {
        return NZCV::FromX64(cpsr_nzcv);
    }

    void SetPstate(u32 new_pstate) {
        cpsr_nzcv = NZCV::ToX64(new_pstate);
    }

    void ResetRSB() {
        rsb_location_descriptors.fill(0xFFFFFFFFFFFFFFFFull);
        rsb_codeptrs.fill(0);
    }

    u32 GetFpcr() const;
    u32 GetFpsr() const;
    void SetFpcr(u32 value);
    void SetFpsr(u32 value);

    u64 GetUniqueHash() const noexcept {
        const u64 pc_u64 = pc & A64::LocationDescriptor::pc_mask;
        return pc_u64 | fpcr_location_bits;
    }
};

static_assert(offsetof(A64JitState, reg) == A64JitState::JIT_STATE_BIAS);
static_assert(A64JitState::JitOff(offsetof(A64JitState, sp)) == -128);
static_assert(A64JitState::JitOff(offsetof(A64JitState, exclusive_state)) < 0);

#ifdef _MSC_VER
#    pragma warning(pop)
#endif

using CodePtr = const void*;

}  // namespace Dynarmic::Backend::X64
