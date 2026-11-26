// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <bit>

#include "dynarmic/frontend/A64/translate/a64_translate.h"

#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/frontend/A64/decoder/a64.h"
#include "dynarmic/frontend/A64/translate/impl/impl.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/terminal.h"

namespace Dynarmic::A64 {

namespace {

bool IsValidLogicalImmBitmask(u32 insn) noexcept {
    const bool sf = ((insn >> 31) & 1u) != 0;
    const bool n = ((insn >> 22) & 1u) != 0;
    const u32 imms = (insn >> 10) & 0x3Fu;
    if (!sf && n) {
        return false;
    }
    if (n) {
        return imms != 63u;
    }
    const u32 inv = (~imms) & 0x3Fu;
    if (inv < 2u) {
        return false;
    }
    const u32 len = 31u - static_cast<u32>(std::countl_zero(inv));
    const u32 levels = (1u << len) - 1u;
    return (imms & levels) != levels;
}

// Conservative same-4KiB-page lookahead for Layer 2B Dead-NZCV elimination:
// Returns true iff starting at target_pc (on branch_page), the instruction stream
// unconditionally overwrites all 4 NZCV flags within 24 instructions on branch_page,
// passing ONLY through whitelisted guaranteed flag-neutral, non-branching instructions.
bool OverwritesNZCVBeforeReadSamePage(u64 target_pc, u64 branch_page, const MemoryReadCodeFuncType& memory_read_code) {
    u64 pc = target_pc;
    for (int step = 0; step < 24; ++step, pc += 4) {
        if ((pc & ~u64{0xFFF}) != branch_page) {
            return false;
        }
        const auto insn_opt = memory_read_code(pc);
        if (!insn_opt) {
            return false;
        }
        const u32 insn = *insn_opt;
        const bool sf = ((insn >> 31) & 1u) != 0;

        // Unconditional full-NZCV producers (ADCS/SBCS and CCMP/FCCMP are excluded):
        // ADDS_imm / SUBS_imm (shift in {0,1})
        if ((insn & 0x3F800000u) == 0x31000000u) {
            return true;
        }
        // ADDS_shift / SUBS_shift (shift != 3, and 32-bit imm6 < 32)
        if ((insn & 0x3F200000u) == 0x2B000000u && ((insn >> 22) & 3u) != 3u && (sf || ((insn >> 15) & 1u) == 0)) {
            return true;
        }
        // ADDS_ext / SUBS_ext (imm3 <= 4)
        if ((insn & 0x3FE00000u) == 0x2B200000u && ((insn >> 10) & 7u) <= 4u) {
            return true;
        }
        // ANDS_imm (valid bitmask)
        if ((insn & 0x7F800000u) == 0x72000000u && IsValidLogicalImmBitmask(insn)) {
            return true;
        }
        // ANDS_shift / BICS (32-bit imm6 < 32)
        if ((insn & 0x7F000000u) == 0x6A000000u && (sf || ((insn >> 15) & 1u) == 0)) {
            return true;
        }
        // FCMP / FCMPE (single/double only)
        if ((insn & 0xFF20FC07u) == 0x1E202000u && ((insn >> 22) & 3u) <= 1u) {
            return true;
        }

        // Whitelisted flag-neutral non-branching instructions (NEVER conditional ops, CBZ/TBZ, or branches):
        if (insn == 0xD503201Fu) {
            continue;  // NOP
        }
        // ADD_imm / SUB_imm
        if ((insn & 0x3F800000u) == 0x11000000u) {
            continue;
        }
        // ADD_shift / SUB_shift
        if ((insn & 0x3F200000u) == 0x0B000000u && ((insn >> 22) & 3u) != 3u && (sf || ((insn >> 15) & 1u) == 0)) {
            continue;
        }
        // ADD_ext / SUB_ext
        if ((insn & 0x3FE00000u) == 0x0B200000u && ((insn >> 10) & 7u) <= 4u) {
            continue;
        }
        // AND_imm / ORR_imm / EOR_imm
        if (((insn & 0x7F800000u) == 0x12000000u || (insn & 0x7F800000u) == 0x32000000u || (insn & 0x7F800000u) == 0x52000000u) &&
            IsValidLogicalImmBitmask(insn)) {
            continue;
        }
        // AND/BIC/ORR/ORN/EOR/EON_shift
        if (((insn & 0x7F000000u) == 0x0A000000u || (insn & 0x7F000000u) == 0x2A000000u || (insn & 0x7F000000u) == 0x4A000000u) &&
            (sf || ((insn >> 15) & 1u) == 0)) {
            continue;
        }
        // MOVN / MOVZ / MOVK
        if ((insn & 0x1F800000u) == 0x12800000u && ((insn >> 29) & 3u) != 1u && (sf || ((insn >> 21) & 3u) < 2u)) {
            continue;
        }
        // ADR / ADRP
        if ((insn & 0x1F000000u) == 0x10000000u) {
            continue;
        }
        // SBFM / BFM / UBFM
        if ((insn & 0x1F800000u) == 0x13000000u && ((insn >> 29) & 3u) != 3u && (sf == (((insn >> 22) & 1u) != 0))) {
            continue;
        }
        // EXTR
        if ((insn & 0x7FA00000u) == 0x13800000u &&
            (sf == (((insn >> 22) & 1u) != 0)) && (sf || ((insn >> 15) & 1u) == 0)) {
            continue;
        }
        // LDR / STR unsigned immediate (GPR & FP/SIMD)
        if ((insn & 0x3B000000u) == 0x39000000u) {
            const bool is_vec = ((insn >> 26) & 1u) != 0;
            const u32 size = (insn >> 30) & 3u;
            const u32 opc = (insn >> 22) & 3u;
            if (is_vec ? (opc <= 1u || size == 0u) : (!(size == 3u && opc >= 2u) && !(size == 2u && opc == 3u))) {
                continue;
            }
        }
        // LDUR / STUR (unscaled imm), pre-indexed & post-indexed LDR / STR (GPR & FP/SIMD)
        if ((insn & 0x3B200000u) == 0x38000000u && ((insn >> 10) & 3u) != 2u) {
            const bool is_vec = ((insn >> 26) & 1u) != 0;
            const u32 size = (insn >> 30) & 3u;
            const u32 opc = (insn >> 22) & 3u;
            if (is_vec ? (opc <= 1u || size == 0u) : (!(size == 3u && opc >= 2u) && !(size == 2u && opc == 3u))) {
                continue;
            }
        }
        // LDR / STR register offset (GPR & FP/SIMD)
        if ((insn & 0x3B200C00u) == 0x38200800u && ((insn >> 14) & 1u) != 0) {
            const bool is_vec = ((insn >> 26) & 1u) != 0;
            const u32 size = (insn >> 30) & 3u;
            const u32 opc = (insn >> 22) & 3u;
            if (is_vec ? (opc <= 1u || size == 0u) : (!(size == 3u && opc >= 2u) && !(size == 2u && opc == 3u))) {
                continue;
            }
        }
        // LDP / STP / LDNP / STNP (GPR & FP/SIMD)
        if ((insn & 0x3A000000u) == 0x28000000u) {
            const bool is_vec = ((insn >> 26) & 1u) != 0;
            const u32 opc = (insn >> 30) & 3u;
            const bool is_load = ((insn >> 22) & 1u) != 0;
            const u32 addr_mode = (insn >> 23) & 3u;
            if (is_vec ? (opc != 3u) : (opc != 3u && !(opc == 1u && (!is_load || addr_mode == 0u)))) {
                continue;
            }
        }
        // LDR literal (GPR & FP/SIMD)
        if ((insn & 0x3B000000u) == 0x18000000u && ((insn >> 30) & 3u) != 3u) {
            continue;
        }
        // MADD / MSUB
        if ((insn & 0x7FE00000u) == 0x1B000000u) {
            continue;
        }
        // SMADDL / SMSUBL / UMADDL / UMSUBL / SMULH / UMULH
        if ((insn & 0xFF600000u) == 0x9B200000u || (insn & 0xFF60FC00u) == 0x9B407C00u) {
            continue;
        }
        // Data-processing 2-source: UDIV / SDIV / LSLV / LSRV / ASRV / RORV
        if ((insn & 0x7FE00000u) == 0x1AC00000u) {
            const u32 op2 = (insn >> 10) & 0x3Fu;
            if (op2 == 2u || op2 == 3u || (op2 >= 8u && op2 <= 11u)) {
                continue;
            }
        }
        // Data-processing 1-source: RBIT / REV16 / REV32 / REV / CLZ / CLS
        if ((insn & 0x7FFF0000u) == 0x5AC00000u) {
            const u32 op1 = (insn >> 10) & 0x3Fu;
            if (op1 <= 5u && !(op1 == 3u && !sf)) {
                continue;
            }
        }
        // Scalar FP 1-source: FMOV / FABS / FNEG / FSQRT / FCVT / FRINT* (strictly excludes FCMP/FCCMP/FCSEL)
        if ((insn & 0xFF207C00u) == 0x1E204000u) {
            const u32 ftype = (insn >> 22) & 3u;
            const u32 fop = (insn >> 15) & 0x3Fu;
            if (ftype <= 1u && (fop <= 3u || fop == 4u || fop == 5u || fop == 7u || (fop >= 8u && fop <= 15u && fop != 13u))) {
                continue;
            }
        }
        // Scalar FP 2-source: FMUL / FDIV / FADD / FSUB / FMAX / FMIN / FMAXNM / FMINNM / FNMUL
        if ((insn & 0xFF200C00u) == 0x1E200800u && ((insn >> 22) & 3u) <= 1u && ((insn >> 12) & 0xFu) <= 8u) {
            continue;
        }
        // Scalar FP 3-source: FMADD / FMSUB / FNMADD / FNMSUB
        if ((insn & 0xFF000000u) == 0x1F000000u && ((insn >> 22) & 3u) <= 1u) {
            continue;
        }
        // Scalar FP immediate: FMOV (scalar, imm)
        if ((insn & 0xFF201FE0u) == 0x1E201000u && ((insn >> 22) & 3u) <= 1u) {
            continue;
        }
        // Scalar FP <-> Integer conversions & FMOV (general)
        if ((insn & 0x7F20FC00u) == 0x1E200000u) {
            const u32 ftype = (insn >> 22) & 3u;
            const u32 mode_op = (insn >> 16) & 0x1Fu;
            if (ftype <= 1u && ((0x030303FFu >> mode_op) & 1u) != 0 &&
                !((mode_op == 6u || mode_op == 7u) && (sf != (ftype == 1u)))) {
                continue;
            }
        }
        // Advanced SIMD (NEON) vector bitwise (AND/BIC/ORR/MOV/ORN/EOR/BSL/BIT/BIF)
        if ((insn & 0x9F20FC00u) == 0x0E201C00u) {
            continue;
        }
        // Advanced SIMD vector FP three-same (FADD/FSUB/FMUL/FDIV/FMLA/FMLS/FMAX/FMIN/FCM*/etc.)
        if ((insn & 0x9F20CC00u) == 0x0E20C400u) {
            const bool q = ((insn >> 30) & 1u) != 0;
            const bool sz = ((insn >> 22) & 1u) != 0;
            if (!sz || q) {
                const u32 key = (((insn >> 29) & 1u) << 4) | (((insn >> 23) & 1u) << 3) | ((insn >> 11) & 7u);
                if (((0x75FDC7DFu >> key) & 1u) != 0) {
                    continue;
                }
            }
        }
        // Advanced SIMD vector FP indexed (FMLA/FMLS/FMUL/FMULX by element)
        if ((insn & 0x9F803400u) == 0x0F801000u) {
            const bool q = ((insn >> 30) & 1u) != 0;
            const bool sz = ((insn >> 22) & 1u) != 0;
            const bool u = ((insn >> 29) & 1u) != 0;
            const u32 op_hi = (insn >> 14) & 3u;
            if ((!sz || q) && (u ? (op_hi == 2u) : (op_hi <= 2u))) {
                continue;
            }
        }
        // Advanced SIMD vector integer ADD / SUB / MUL / MLA / MLS / CM* / SMAX / SMIN / UMAX / UMIN
        if ((insn & 0x9F200400u) == 0x0E200400u) {
            const bool q = ((insn >> 30) & 1u) != 0;
            const u32 sz = (insn >> 22) & 3u;
            const u32 vop = (insn >> 11) & 0x1Fu;
            if (!(sz == 3u && !q)) {
                if (vop == 16u || vop == 17u || vop == 6u || vop == 7u ||
                    (sz != 3u && (vop == 12u || vop == 13u || vop == 18u || (vop == 19u && ((insn >> 29) & 1u) == 0)))) {
                    continue;
                }
            }
        }
        // Advanced SIMD DUP / INS (general) / UMOV / SMOV
        if ((insn & 0x9FE08400u) == 0x0E000400u && ((insn >> 16) & 0x1Fu) != 0) {
            const u32 sub = (insn >> 11) & 0xFu;
            const bool q = ((insn >> 30) & 1u) != 0;
            const bool u = ((insn >> 29) & 1u) != 0;
            if (!u && (sub == 0u || sub == 1u || (sub == 3u && q) || sub == 5u || sub == 7u)) {
                continue;
            }
        }
        // Advanced SIMD UZP1/2, TRN1/2, ZIP1/2
        if ((insn & 0x9F209C00u) == 0x0E001800u && ((insn >> 12) & 3u) != 0) {
            const bool q = ((insn >> 30) & 1u) != 0;
            const u32 sz = (insn >> 22) & 3u;
            if (!(sz == 3u && !q)) {
                continue;
            }
        }
        // Advanced SIMD EXT
        if ((insn & 0xBF208400u) == 0x2E000000u && (((insn >> 30) & 1u) != 0 || ((insn >> 14) & 1u) == 0)) {
            continue;
        }
        // Advanced SIMD MOVI / MVNI / ORR_imm / BIC_imm / FMOV_2 (vector immediate)
        if ((insn & 0x9FF80C00u) == 0x0F000400u) {
            continue;
        }

        return false;
    }
    return false;
}

}  // namespace

void Translate(IR::Block& block, LocationDescriptor descriptor, MemoryReadCodeFuncType memory_read_code, TranslationOptions options) {
    const bool single_step = descriptor.SingleStepping();
    const bool do_dead_nzcv_lookahead = options.dead_nzcv_lookahead && !single_step;
    TranslatorVisitor visitor{block, descriptor, std::move(options), &memory_read_code};

    bool should_continue = true;
    do {
        const u64 pc = visitor.ir.current_location->PC();
        if (const auto instruction = memory_read_code(pc)) {
            if (auto decoder = Decode<TranslatorVisitor, bool>(visitor, *instruction)) {
                should_continue = *decoder;
            } else {
                should_continue = visitor.RaiseException(Exception::UnallocatedEncoding);
            }
        } else {
            should_continue = visitor.RaiseException(Exception::NoExecuteFault);
        }
        visitor.ir.current_location = visitor.ir.current_location->AdvancePC(4);
        block.CycleCount()++;
    } while (should_continue && !single_step);

    if (single_step && should_continue) {
        visitor.ir.SetTerm(IR::Term::LinkBlock{*visitor.ir.current_location});
    }
    ASSERT(block.HasTerminal() && "Terminal has not been set");
    block.SetEndLocation(*visitor.ir.current_location);

    if (do_dead_nzcv_lookahead) {
        auto extract_target = [](const IR::Term::LeafTerminal& t) -> std::optional<LocationDescriptor> {
            if (const auto* lb = std::get_if<IR::Term::LinkBlock>(&t)) {
                return LocationDescriptor{lb->next};
            }
            if (const auto* lbf = std::get_if<IR::Term::LinkBlockFast>(&t)) {
                return LocationDescriptor{lbf->next};
            }
            return std::nullopt;
        };
        const u64 branch_page = (visitor.ir.current_location->PC() - 4) & ~u64{0xFFF};
        if (const auto* term_if = std::get_if<IR::Term::If>(&block.terminal)) {
            const auto then_loc = extract_target(term_if->then_);
            const auto else_loc = extract_target(term_if->else_);
            if (then_loc && else_loc &&
                OverwritesNZCVBeforeReadSamePage(then_loc->PC(), branch_page, memory_read_code) &&
                OverwritesNZCVBeforeReadSamePage(else_loc->PC(), branch_page, memory_read_code)) {
                block.dead_nzcv_at_exit = true;
            }
        } else if (const auto* term_cb = std::get_if<IR::Term::CheckBit>(&block.terminal)) {
            const auto then_loc = extract_target(term_cb->then_);
            const auto else_loc = extract_target(term_cb->else_);
            if (then_loc && else_loc &&
                OverwritesNZCVBeforeReadSamePage(then_loc->PC(), branch_page, memory_read_code) &&
                OverwritesNZCVBeforeReadSamePage(else_loc->PC(), branch_page, memory_read_code)) {
                block.dead_nzcv_at_exit = true;
            }
        } else if (const auto* term_leaf = std::get_if<IR::Term::LeafTerminal>(&block.terminal)) {
            if (const auto next_loc = extract_target(*term_leaf)) {
                if (OverwritesNZCVBeforeReadSamePage(next_loc->PC(), branch_page, memory_read_code)) {
                    block.dead_nzcv_at_exit = true;
                }
            }
        }
    }
}

bool TranslateSingleInstruction(IR::Block& block, LocationDescriptor descriptor, u32 instruction) {
    TranslatorVisitor visitor{block, descriptor, {}};

    bool should_continue = false;
    if (auto const decoder = Decode<TranslatorVisitor, bool>(visitor, instruction))
        should_continue = *decoder;

    visitor.ir.current_location = visitor.ir.current_location->AdvancePC(4);
    block.CycleCount()++;
    block.SetEndLocation(*visitor.ir.current_location);
    return should_continue;
}

}  // namespace Dynarmic::A64

// ls -l | awk '{print "#include \"dynarmic/frontend/A64/translate/impl/" $9 "\""}'
#include "dynarmic/frontend/A64/translate/impl/a64_branch.cpp"
#include "dynarmic/frontend/A64/translate/impl/a64_exception_generating.cpp"
#include "dynarmic/frontend/A64/translate/impl/data_processing_addsub.cpp"
#include "dynarmic/frontend/A64/translate/impl/data_processing_bitfield.cpp"
#include "dynarmic/frontend/A64/translate/impl/data_processing_conditional_compare.cpp"
#include "dynarmic/frontend/A64/translate/impl/data_processing_conditional_select.cpp"
#include "dynarmic/frontend/A64/translate/impl/data_processing_crc32.cpp"
#include "dynarmic/frontend/A64/translate/impl/data_processing_logical.cpp"
#include "dynarmic/frontend/A64/translate/impl/data_processing_multiply.cpp"
#include "dynarmic/frontend/A64/translate/impl/data_processing_pcrel.cpp"
#include "dynarmic/frontend/A64/translate/impl/data_processing_register.cpp"
#include "dynarmic/frontend/A64/translate/impl/data_processing_shift.cpp"
#include "dynarmic/frontend/A64/translate/impl/floating_point_compare.cpp"
#include "dynarmic/frontend/A64/translate/impl/floating_point_conditional_compare.cpp"
#include "dynarmic/frontend/A64/translate/impl/floating_point_conditional_select.cpp"
#include "dynarmic/frontend/A64/translate/impl/floating_point_conversion_fixed_point.cpp"
#include "dynarmic/frontend/A64/translate/impl/floating_point_conversion_integer.cpp"
#include "dynarmic/frontend/A64/translate/impl/floating_point_data_processing_one_register.cpp"
#include "dynarmic/frontend/A64/translate/impl/floating_point_data_processing_three_register.cpp"
#include "dynarmic/frontend/A64/translate/impl/floating_point_data_processing_two_register.cpp"
#include "dynarmic/frontend/A64/translate/impl/impl.cpp"
#include "dynarmic/frontend/A64/translate/impl/impl.h"
#include "dynarmic/frontend/A64/translate/impl/load_store_exclusive.cpp"
#include "dynarmic/frontend/A64/translate/impl/load_store_atomic.cpp"
#include "dynarmic/frontend/A64/translate/impl/memory_tagging.cpp"
#include "dynarmic/frontend/A64/translate/impl/pointer_authentication.cpp"
#include "dynarmic/frontend/A64/translate/impl/load_store_load_literal.cpp"
#include "dynarmic/frontend/A64/translate/impl/load_store_multiple_structures.cpp"
#include "dynarmic/frontend/A64/translate/impl/load_store_no_allocate_pair.cpp"
#include "dynarmic/frontend/A64/translate/impl/load_store_register_immediate.cpp"
#include "dynarmic/frontend/A64/translate/impl/load_store_register_pair.cpp"
#include "dynarmic/frontend/A64/translate/impl/load_store_register_register_offset.cpp"
#include "dynarmic/frontend/A64/translate/impl/load_store_register_unprivileged.cpp"
#include "dynarmic/frontend/A64/translate/impl/load_store_single_structure.cpp"
#include "dynarmic/frontend/A64/translate/impl/move_wide.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_across_lanes.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_aes.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_copy.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_crypto_four_register.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_crypto_three_register.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_extract.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_modified_immediate.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_permute.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_scalar_pairwise.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_scalar_shift_by_immediate.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_scalar_three_different.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_scalar_three_same.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_scalar_two_register_misc.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_scalar_x_indexed_element.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_sha512.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_sha.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_shift_by_immediate.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_table_lookup.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_three_different.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_three_same.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_three_same_extra.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_two_register_misc.cpp"
#include "dynarmic/frontend/A64/translate/impl/simd_vector_x_indexed_element.cpp"
#include "dynarmic/frontend/A64/translate/impl/sys_dc.cpp"
#include "dynarmic/frontend/A64/translate/impl/sys_ic.cpp"
#include "dynarmic/frontend/A64/translate/impl/system.cpp"
#include "dynarmic/frontend/A64/translate/impl/system_flag_format.cpp"
#include "dynarmic/frontend/A64/translate/impl/system_flag_manipulation.cpp"
