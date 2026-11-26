/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <array>
#include <optional>

#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {

static bool SharedDecodeAndOperation(TranslatorVisitor& v, bool wback, IR::MemOp memop, bool Q, std::optional<Reg> Rm, Imm<4> opcode, Imm<2> size, Reg Rn, Vec Vt) {
    const size_t datasize = Q ? 128 : 64;
    const size_t esize = 8 << size.ZeroExtend<size_t>();
    const size_t elements = datasize / esize;
    const size_t ebytes = esize / 8;

    size_t rpt, selem;
    switch (opcode.ZeroExtend()) {
    case 0b0000:
        rpt = 1;
        selem = 4;
        break;
    case 0b0010:
        rpt = 4;
        selem = 1;
        break;
    case 0b0100:
        rpt = 1;
        selem = 3;
        break;
    case 0b0110:
        rpt = 3;
        selem = 1;
        break;
    case 0b0111:
        rpt = 1;
        selem = 1;
        break;
    case 0b1000:
        rpt = 1;
        selem = 2;
        break;
    case 0b1010:
        rpt = 2;
        selem = 1;
        break;
    default:
        return v.UnallocatedEncoding();
    }
    ASSERT(rpt == 1 || selem == 1);

    if ((size == 0b11 && !Q) && selem != 1) {
        return v.ReservedValue();
    }

    IR::U64 address;
    if (Rn == Reg::SP) {
        // TODO: Check SP Alignment
        address = v.SP(64);
    } else {
        address = v.X(64, Rn);
    }

    u64 byte_offs = 0;
    if (selem == 1) {
        if (memop == IR::MemOp::LOAD) {
            std::array<IR::UAnyU128, 4> loaded{};
            for (size_t r = 0; r < rpt; r++) {
                const IR::U64 elem_addr = (byte_offs == 0) ? address : IR::U64{v.ir.Add(address, v.ir.Imm64(byte_offs))};
                loaded[r] = v.Mem(elem_addr, ebytes * elements, IR::AccType::VEC);
                byte_offs += ebytes * elements;
            }
            for (size_t r = 0; r < rpt; r++) {
                const Vec tt = static_cast<Vec>((VecNumber(Vt) + r) % 32);
                v.V_scalar(datasize, tt, loaded[r]);
            }
        } else {
            for (size_t r = 0; r < rpt; r++) {
                const Vec tt = static_cast<Vec>((VecNumber(Vt) + r) % 32);
                const IR::U64 elem_addr = (byte_offs == 0) ? address : IR::U64{v.ir.Add(address, v.ir.Imm64(byte_offs))};
                const IR::UAnyU128 vec = v.V_scalar(datasize, tt);
                v.Mem(elem_addr, ebytes * elements, IR::AccType::VEC, vec);
                byte_offs += ebytes * elements;
            }
        }
    } else {
        for (size_t e = 0; e < elements; e++) {
            for (size_t s = 0; s < selem; s++) {
                const Vec tt = static_cast<Vec>((VecNumber(Vt) + s) % 32);
                const IR::U64 elem_addr = (byte_offs == 0) ? address : IR::U64{v.ir.Add(address, v.ir.Imm64(byte_offs))};
                if (memop == IR::MemOp::LOAD) {
                    const IR::UAny elem = v.Mem(elem_addr, ebytes, IR::AccType::VEC);
                    const IR::U128 vec = v.ir.VectorSetElement(esize, v.V(datasize, tt), e, elem);
                    v.V(datasize, tt, vec);
                } else {
                    const IR::UAny elem = v.ir.VectorGetElement(esize, v.V(datasize, tt), e);
                    v.Mem(elem_addr, ebytes, IR::AccType::VEC, elem);
                }
                byte_offs += ebytes;
            }
        }
    }

    if (wback) {
        const IR::U64 wb_offs = (*Rm != Reg::SP) ? IR::U64{v.X(64, *Rm)} : v.ir.Imm64(byte_offs);
        const IR::U64 wb_addr = v.ir.Add(address, wb_offs);

        if (Rn == Reg::SP) {
            v.SP(64, wb_addr);
        } else {
            v.X(64, Rn, wb_addr);
        }
    }

    return true;
}

bool TranslatorVisitor::STx_mult_1(bool Q, Imm<4> opcode, Imm<2> size, Reg Rn, Vec Vt) {
    const bool wback = false;
    const auto memop = IR::MemOp::STORE;
    return SharedDecodeAndOperation(*this, wback, memop, Q, {}, opcode, size, Rn, Vt);
}

bool TranslatorVisitor::STx_mult_2(bool Q, Reg Rm, Imm<4> opcode, Imm<2> size, Reg Rn, Vec Vt) {
    const bool wback = true;
    const auto memop = IR::MemOp::STORE;
    return SharedDecodeAndOperation(*this, wback, memop, Q, Rm, opcode, size, Rn, Vt);
}

bool TranslatorVisitor::LDx_mult_1(bool Q, Imm<4> opcode, Imm<2> size, Reg Rn, Vec Vt) {
    const bool wback = false;
    const auto memop = IR::MemOp::LOAD;
    return SharedDecodeAndOperation(*this, wback, memop, Q, {}, opcode, size, Rn, Vt);
}

bool TranslatorVisitor::LDx_mult_2(bool Q, Reg Rm, Imm<4> opcode, Imm<2> size, Reg Rn, Vec Vt) {
    const bool wback = true;
    const auto memop = IR::MemOp::LOAD;
    return SharedDecodeAndOperation(*this, wback, memop, Q, Rm, opcode, size, Rn, Vt);
}

}  // namespace Dynarmic::A64
