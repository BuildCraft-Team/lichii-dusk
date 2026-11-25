/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {

bool TranslatorVisitor::BRK(Imm<16> /*imm16*/) {
    return RaiseException(Exception::Breakpoint);
}

bool TranslatorVisitor::SVC(Imm<16> imm16) {
    const u32 swi = imm16.ZeroExtend();
    if (options.inline_fast_svcs && !ir.current_location->SingleStepping() && (swi == 0x10 || swi == 0x1E)) {
        // Bit 31 signals EmitA64CallSupervisor to clear exclusive_state and mark *entered_kernel_ptr = 1
        // inline without a HostCall or block break.
        ir.CallSupervisor(0x8000'0000u | swi);
        if (swi == 0x10) {
            X(64, Reg::R0, ir.Imm64(options.core_index));
        } else {
            X(64, Reg::R0, ir.GetCNTPCT());
        }
        return true;
    }
    const bool has_fast_thunk =
        (swi == 0x0B && options.fast_svc_0b) ||
        (swi == 0x1A && options.fast_svc_1a) ||
        (swi == 0x1B && options.fast_svc_1b) ||
        (swi == 0x1D && options.fast_svc_1d);
    if (has_fast_thunk && !ir.current_location->SingleStepping() && memory_read_code != nullptr) {
        const u64 cur_pc = ir.current_location->PC();
        const u64 next_pc = cur_pc + 4;
        if ((next_pc & ~u64{0xFFF}) == (cur_pc & ~u64{0xFFF})) {
            if (const auto next_insn = (*memory_read_code)(next_pc); next_insn && *next_insn == 0xD65F03C0u) {
                // Co-emit `SVC; RET` in one block: bit 30 instructs EmitA64CallSupervisor to emit
                // an inline CheckHalt immediately after the fast SVC thunk returns.
                ir.SetPC(ir.Imm64(next_pc));
                ir.CallSupervisor(0x4000'0000u | swi);
                return true;
            }
        }
    }
    ir.SetPC(ir.Imm64(ir.current_location->PC() + 4));
    ir.CallSupervisor(swi);
    ir.SetTerm(IR::Term::CheckHalt{IR::Term::LinkBlockFast{ir.current_location->AdvancePC(4)}});
    return false;
}

}  // namespace Dynarmic::A64
