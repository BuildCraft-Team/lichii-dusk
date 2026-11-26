// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <cstddef>

#include "common/common_types.h"

namespace Dynarmic::Backend::X64 {

struct JitStateInfo {
    template<typename JitStateType>
    JitStateInfo(const JitStateType&, size_t rsb_ptr_mask_ = JitStateType::RSB_PTR_MASK)
            : jit_state_bias(JitStateType::JIT_STATE_BIAS)
            , offsetof_guest_MXCSR(JitStateType::JitOff(offsetof(JitStateType, guest_MXCSR)))
            , offsetof_asimd_MXCSR(JitStateType::JitOff(offsetof(JitStateType, asimd_MXCSR)))
            , offsetof_rsb_ptr(JitStateType::JitOff(offsetof(JitStateType, rsb_ptr)))
            , rsb_ptr_mask(rsb_ptr_mask_ & JitStateType::RSB_PTR_MASK)
            , offsetof_rsb_location_descriptors(JitStateType::JitOff(offsetof(JitStateType, rsb_location_descriptors)))
            , offsetof_rsb_codeptrs(JitStateType::JitOff(offsetof(JitStateType, rsb_codeptrs)))
            , offsetof_cpsr_nzcv(JitStateType::JitOff(offsetof(JitStateType, cpsr_nzcv)))
            , offsetof_fpsr_exc(JitStateType::JitOff(offsetof(JitStateType, fpsr_exc)))
            , offsetof_fpsr_qc(JitStateType::JitOff(offsetof(JitStateType, fpsr_qc)))
            , offsetof_halt_reason(JitStateType::JitOff(offsetof(JitStateType, halt_reason))) {}

    const s32 jit_state_bias;
    const s32 offsetof_guest_MXCSR;
    const s32 offsetof_asimd_MXCSR;
    const s32 offsetof_rsb_ptr;
    const size_t rsb_ptr_mask;
    const s32 offsetof_rsb_location_descriptors;
    const s32 offsetof_rsb_codeptrs;
    const s32 offsetof_cpsr_nzcv;
    const s32 offsetof_fpsr_exc;
    const s32 offsetof_fpsr_qc;
    const s32 offsetof_halt_reason;
};

}  // namespace Dynarmic::Backend::X64
