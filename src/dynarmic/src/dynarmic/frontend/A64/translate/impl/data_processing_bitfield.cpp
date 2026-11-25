/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {

bool TranslatorVisitor::SBFM(bool sf, bool N, Imm<6> immr, Imm<6> imms, Reg Rn, Reg Rd) {
    if (sf && !N) {
        return ReservedValue();
    }

    if (!sf && (N || immr.Bit<5>() || imms.Bit<5>())) {
        return ReservedValue();
    }

    const u8 R = immr.ZeroExtend<u8>();
    const u8 S = imms.ZeroExtend<u8>();
    if (!DecodeBitMasks(N, imms, immr, false)) {
        return ReservedValue();
    }

    const size_t datasize = sf ? 64 : 32;
    const auto src = X(datasize, Rn);

    if (S == datasize - 1) {
        // ASR
        X(datasize, Rd, ir.ArithmeticShiftRight(src, ir.Imm8(R)));
        return true;
    }
    if (S >= R) {
        // SBFX: sign-extend src[S:R] via shl + sar (2 shifts instead of 9-11 insns).
        const u8 left = static_cast<u8>(datasize - 1 - S);
        const u8 right = static_cast<u8>(left + R);
        X(datasize, Rd, ir.ArithmeticShiftRight(ir.LogicalShiftLeft(src, ir.Imm8(left)), ir.Imm8(right)));
        return true;
    }

    // SBFIZ (S < R): insert src[S:0] at bit (datasize - R), sign-extending bit S and zeroing lower bits.
    const u8 left = static_cast<u8>(datasize - 1 - S);
    const u8 right = static_cast<u8>(R - 1 - S);
    const auto shifted = ir.LogicalShiftLeft(src, ir.Imm8(left));
    X(datasize, Rd, right == 0 ? shifted : ir.ArithmeticShiftRight(shifted, ir.Imm8(right)));
    return true;
}

bool TranslatorVisitor::BFM(bool sf, bool N, Imm<6> immr, Imm<6> imms, Reg Rn, Reg Rd) {
    if (sf && !N) {
        return ReservedValue();
    }

    if (!sf && (N || immr.Bit<5>() || imms.Bit<5>())) {
        return ReservedValue();
    }

    const u8 R = immr.ZeroExtend<u8>();
    const u8 S = imms.ZeroExtend<u8>();
    const auto masks = DecodeBitMasks(N, imms, immr, false);
    if (!masks) {
        return ReservedValue();
    }

    const size_t datasize = sf ? 64 : 32;
    const auto dst = X(datasize, Rd);
    const auto src = X(datasize, Rn);

    if (S >= R) {
        // BFXIL: insert src[S:R] into dst[S-R:0].
        const u8 width = static_cast<u8>(S - R + 1);
        if (width == datasize) {
            X(datasize, Rd, src);
            return true;
        }
        const u64 insert_mask = (u64{1} << width) - 1;
        const IR::U32U64 src_bits = (R == 0) ? IR::U32U64{src} : IR::U32U64{ir.LogicalShiftRight(src, ir.Imm8(R))};
        X(datasize, Rd, ir.Or(ir.And(dst, I(datasize, ~insert_mask)), ir.And(src_bits, I(datasize, insert_mask))));
        return true;
    }

    // BFI: insert src[S:0] into dst[datasize-R+S : datasize-R].
    const u8 lsb = static_cast<u8>(datasize - R);
    const u8 width = static_cast<u8>(S + 1);
    const u64 width_mask = (u64{1} << width) - 1;
    const u64 insert_mask = width_mask << lsb;
    const IR::U32U64 src_bits = [&]() -> IR::U32U64 {
        if (lsb + width == datasize) {
            return ir.LogicalShiftLeft(src, ir.Imm8(lsb));
        }
        if (width <= 31) {
            return ir.LogicalShiftLeft(ir.And(src, I(datasize, width_mask)), ir.Imm8(lsb));
        }
        return ir.And(ir.LogicalShiftLeft(src, ir.Imm8(lsb)), I(datasize, insert_mask));
    }();
    X(datasize, Rd, ir.Or(ir.And(dst, I(datasize, ~insert_mask)), src_bits));
    return true;
}

bool TranslatorVisitor::UBFM(bool sf, bool N, Imm<6> immr, Imm<6> imms, Reg Rn, Reg Rd) {
    if (sf && !N) {
        return ReservedValue();
    }

    if (!sf && (N || immr.Bit<5>() || imms.Bit<5>())) {
        return ReservedValue();
    }

    const u8 R = immr.ZeroExtend<u8>();
    const u8 S = imms.ZeroExtend<u8>();
    const auto masks = DecodeBitMasks(N, imms, immr, false);
    if (!masks) {
        return ReservedValue();
    }

    const size_t datasize = sf ? 64 : 32;
    const auto src = X(datasize, Rn);

    if (S == datasize - 1) {
        // LSR
        X(datasize, Rd, ir.LogicalShiftRight(src, ir.Imm8(R)));
        return true;
    }
    if (S + 1 == R) {
        // LSL (also unlocks scaled-index LEA folding in x64 backend)
        X(datasize, Rd, ir.LogicalShiftLeft(src, ir.Imm8(static_cast<u8>(datasize - R))));
        return true;
    }
    if (S >= R) {
        // UBFX (includes UXTB: R=0,S=7, UXTH: R=0,S=15, UXTW: R=0,S=31)
        const u8 width = static_cast<u8>(S - R + 1);
        if (width <= 31) {
            const u64 mask = (u64{1} << width) - 1;
            const IR::U32U64 shifted = R == 0 ? IR::U32U64{src} : IR::U32U64{ir.LogicalShiftRight(src, ir.Imm8(R))};
            X(datasize, Rd, ir.And(shifted, I(datasize, mask)));
            return true;
        }
        if (R == 0 && width == 32 && datasize == 64) {
            X(datasize, Rd, ir.And(src, I(64, 0xFFFF'FFFFULL)));
            return true;
        }
        const u8 left = static_cast<u8>(datasize - 1 - S);
        const u8 right = static_cast<u8>(datasize - width);
        X(datasize, Rd, ir.LogicalShiftRight(ir.LogicalShiftLeft(src, ir.Imm8(left)), ir.Imm8(right)));
        return true;
    }

    const auto bot = ir.And(ir.RotateRight(src, ir.Imm8(R)), I(datasize, masks->wmask));

    X(datasize, Rd, ir.And(bot, I(datasize, masks->tmask)));
    return true;
}

bool TranslatorVisitor::ASR_1(Imm<5> immr, Reg Rn, Reg Rd) {
    const auto src = X(32, Rn);
    const auto result = ir.ArithmeticShiftRightMasked(src, ir.Imm32(immr.ZeroExtend<u32>()));
    X(32, Rd, result);
    return true;
}

bool TranslatorVisitor::ASR_2(Imm<6> immr, Reg Rn, Reg Rd) {
    const auto src = X(64, Rn);
    const auto result = ir.ArithmeticShiftRightMasked(src, ir.Imm64(immr.ZeroExtend<u64>()));
    X(64, Rd, result);
    return true;
}

bool TranslatorVisitor::SXTB_1(Reg Rn, Reg Rd) {
    const auto src = X(32, Rn);
    const auto result = ir.SignExtendToWord(ir.LeastSignificantByte(src));
    X(32, Rd, result);
    return true;
}

bool TranslatorVisitor::SXTB_2(Reg Rn, Reg Rd) {
    const auto src = X(64, Rn);
    const auto result = ir.SignExtendToLong(ir.LeastSignificantByte(src));
    X(64, Rd, result);
    return true;
}

bool TranslatorVisitor::SXTH_1(Reg Rn, Reg Rd) {
    const auto src = X(32, Rn);
    const auto result = ir.SignExtendToWord(ir.LeastSignificantHalf(src));
    X(32, Rd, result);
    return true;
}

bool TranslatorVisitor::SXTH_2(Reg Rn, Reg Rd) {
    const auto src = X(64, Rn);
    const auto result = ir.SignExtendToLong(ir.LeastSignificantHalf(src));
    X(64, Rd, result);
    return true;
}

bool TranslatorVisitor::SXTW(Reg Rn, Reg Rd) {
    const auto src = X(64, Rn);
    const auto result = ir.SignExtendToLong(ir.LeastSignificantWord(src));
    X(64, Rd, result);
    return true;
}

bool TranslatorVisitor::EXTR(bool sf, bool N, Reg Rm, Imm<6> imms, Reg Rn, Reg Rd) {
    if (N != sf) {
        return UnallocatedEncoding();
    }

    if (!sf && imms.Bit<5>()) {
        return ReservedValue();
    }

    const size_t datasize = sf ? 64 : 32;

    const IR::U32U64 m = X(datasize, Rm);
    const IR::U32U64 n = X(datasize, Rn);
    const IR::U32U64 result = ir.ExtractRegister(m, n, ir.Imm8(imms.ZeroExtend<u8>()));

    X(datasize, Rd, result);
    return true;
}

}  // namespace Dynarmic::A64
