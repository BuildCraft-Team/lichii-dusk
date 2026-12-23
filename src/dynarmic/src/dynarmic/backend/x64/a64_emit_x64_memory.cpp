// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <array>
#include <atomic>
#include <cstdlib>
#include <initializer_list>
#include <tuple>
#include <utility>

#include <fmt/format.h>
#include <fmt/ostream.h>
#include "dynarmic/mcl/integer_of_size.hpp"
#include "dynarmic/backend/x64/xbyak.h"

#include "dynarmic/backend/x64/a64_emit_x64.h"
#include "dynarmic/backend/x64/abi.h"
#include "dynarmic/backend/x64/devirtualize.h"
#include "dynarmic/backend/x64/emit_x64_memory.h"
#include "dynarmic/backend/x64/exclusive_monitor_friend.h"
#include "dynarmic/backend/x64/perf_map.h"
#include "dynarmic/common/spin_lock_x64.h"
#include "dynarmic/interface/exclusive_monitor.h"

namespace Dynarmic::Backend::X64 {

using namespace Xbyak::util;

static void RecordFastmemFault(const A64::UserConfig& conf, bool recompile) {
    if (auto* counters = conf.counters) {
        static_assert(std::atomic_ref<u64>::is_always_lock_free);
        std::atomic_ref{counters->fastmem_faults}.fetch_add(1, std::memory_order_relaxed);
        if (recompile) {
            std::atomic_ref{counters->fastmem_recompiles}.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

void A64EmitX64::GenMemory128Accessors() {
    code.align();
    memory_read_128 = code.getCurr<void (*)()>();
#ifdef _WIN32
    Devirtualize<&A64::UserCallbacks::MemoryRead128>(conf.callbacks).EmitCallWithReturnPointer(code, [&](Xbyak::Reg64 return_value_ptr, [[maybe_unused]] RegList args) {
        code.mov(code.ABI_PARAM3, code.ABI_PARAM2);
        code.lea(rsp, ptr[rsp - (8 + 16 + ABI_SHADOW_SPACE)]);
        code.lea(return_value_ptr, ptr[rsp + ABI_SHADOW_SPACE]);
    });
    code.movups(xmm1, xword[code.ABI_RETURN]);
    code.add(rsp, 8 + 16 + ABI_SHADOW_SPACE);
#else
    code.lea(rsp, ptr[rsp - 8]);
    Devirtualize<&A64::UserCallbacks::MemoryRead128>(conf.callbacks).EmitCall(code);
    if (code.HasHostFeature(HostFeature::SSE41)) {
        code.movq(xmm1, code.ABI_RETURN);
        code.pinsrq(xmm1, code.ABI_RETURN2, 1);
    } else {
        code.movq(xmm1, code.ABI_RETURN);
        code.movq(xmm2, code.ABI_RETURN2);
        code.punpcklqdq(xmm1, xmm2);
    }
    code.add(rsp, 8);
#endif
    code.ret();
    PerfMapRegister(memory_read_128, code.getCurr(), "a64_memory_read_128");

    code.align();
    memory_write_128 = code.getCurr<void (*)()>();
#ifdef _WIN32
    code.lea(rsp, ptr[rsp - (8 + 16 + ABI_SHADOW_SPACE)]);
    code.lea(code.ABI_PARAM3, ptr[rsp + ABI_SHADOW_SPACE]);
    code.movaps(xword[code.ABI_PARAM3], xmm1);
    Devirtualize<&A64::UserCallbacks::MemoryWrite128>(conf.callbacks).EmitCall(code);
    code.add(rsp, 8 + 16 + ABI_SHADOW_SPACE);
#else
    code.lea(rsp, ptr[rsp - 8]);
    if (code.HasHostFeature(HostFeature::SSE41)) {
        code.movq(code.ABI_PARAM3, xmm1);
        code.pextrq(code.ABI_PARAM4, xmm1, 1);
    } else {
        code.movq(code.ABI_PARAM3, xmm1);
        code.punpckhqdq(xmm1, xmm1);
        code.movq(code.ABI_PARAM4, xmm1);
    }
    Devirtualize<&A64::UserCallbacks::MemoryWrite128>(conf.callbacks).EmitCall(code);
    code.add(rsp, 8);
#endif
    code.ret();
    PerfMapRegister(memory_write_128, code.getCurr(), "a64_memory_write_128");

    code.align();
    memory_exclusive_write_128 = code.getCurr<void (*)()>();
#ifdef _WIN32
    code.lea(rsp, ptr[rsp - (8 + 32 + ABI_SHADOW_SPACE)]);
    code.lea(code.ABI_PARAM3, ptr[rsp + ABI_SHADOW_SPACE]);
    code.lea(code.ABI_PARAM4, ptr[rsp + ABI_SHADOW_SPACE + 16]);
    code.movaps(xword[code.ABI_PARAM3], xmm1);
    code.movaps(xword[code.ABI_PARAM4], xmm2);
    Devirtualize<&A64::UserCallbacks::MemoryWriteExclusive128>(conf.callbacks).EmitCall(code);
    code.add(rsp, 8 + 32 + ABI_SHADOW_SPACE);
#else
    code.lea(rsp, ptr[rsp - 8]);
    if (code.HasHostFeature(HostFeature::SSE41)) {
        code.movq(code.ABI_PARAM3, xmm1);
        code.pextrq(code.ABI_PARAM4, xmm1, 1);
        code.movq(code.ABI_PARAM5, xmm2);
        code.pextrq(code.ABI_PARAM6, xmm2, 1);
    } else {
        code.movq(code.ABI_PARAM3, xmm1);
        code.punpckhqdq(xmm1, xmm1);
        code.movq(code.ABI_PARAM4, xmm1);
        code.movq(code.ABI_PARAM5, xmm2);
        code.punpckhqdq(xmm2, xmm2);
        code.movq(code.ABI_PARAM6, xmm2);
    }
    Devirtualize<&A64::UserCallbacks::MemoryWriteExclusive128>(conf.callbacks).EmitCall(code);
    code.add(rsp, 8);
#endif
    code.ret();
    PerfMapRegister(memory_exclusive_write_128, code.getCurr(), "a64_memory_exclusive_write_128");
}

static bool CanInlineA64PageTableLookup(const A64::UserConfig& conf) {
    if (conf.page_table == nullptr || !conf.absolute_offset_page_table || conf.check_halt_on_memory_access) {
        return false;
    }
    if (conf.detect_misaligned_access_via_page_table != 0 &&
        !conf.only_detect_misalignment_via_page_table_on_page_boundary) {
        return false;
    }
    const size_t valid_page_index_bits = conf.page_table_address_space_bits - page_table_const_bits;
    const size_t unused_top_bits = 64 - conf.page_table_address_space_bits;
    return unused_top_bits == 0 || valid_page_index_bits < 32;
}

static void EmitA64PageTableLookupToReg(BlockOfCode& code, const A64::UserConfig& conf,
                                        Xbyak::Reg64 page_reg, Xbyak::Reg64 vaddr_reg,
                                        Xbyak::Label& fail_lbl,
                                        Xbyak::CodeGenerator::LabelType jump_type = Xbyak::CodeGenerator::T_NEAR) {
    const size_t valid_page_index_bits = conf.page_table_address_space_bits - page_table_const_bits;
    const size_t unused_top_bits = 64 - conf.page_table_address_space_bits;
    code.mov(page_reg, vaddr_reg);
    code.shr(page_reg, int(page_table_const_bits));
    if (unused_top_bits != 0) {
        if (conf.silently_mirror_page_table) {
            code.and_(page_reg, u32((u64{1} << valid_page_index_bits) - 1));
        } else {
            code.test(page_reg, static_cast<u32>(~((u64{1} << valid_page_index_bits) - 1)));
            code.jnz(fail_lbl, jump_type);
        }
    }
    if (conf.page_table_log2_stride > 3) {
        code.shl(page_reg, int(conf.page_table_log2_stride));
        code.mov(page_reg, qword[r14 + page_reg]);
    } else {
        code.mov(page_reg, qword[r14 + page_reg * int(1 << conf.page_table_log2_stride)]);
    }
    if (conf.page_table_marked_bit) {
        const u8 bit = static_cast<u8>(*conf.page_table_marked_bit);
        if (bit < 8) {
            code.test(page_reg.cvt8(), u32(1u << bit));
            code.jnz(fail_lbl, jump_type);
        } else if (bit < 32) {
            code.test(page_reg.cvt32(), u32(1u << bit));
            code.jnz(fail_lbl, jump_type);
        } else {
            code.bt(page_reg, bit);
            code.jc(fail_lbl, jump_type);
        }
    }
    if (conf.page_table_pointer_mask == 0) {
        code.test(page_reg, page_reg);
    } else if (std::in_range<s32>(conf.page_table_pointer_mask)) {
        code.and_(page_reg, conf.page_table_pointer_mask);
    } else {
        code.and_(page_reg, qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, page_table_pointer_mask))]);
    }
    if (conf.page_table_sign_extension) {
        code.shl(page_reg, *conf.page_table_sign_extension);
        code.sar(page_reg, *conf.page_table_sign_extension);
    }
    code.jz(fail_lbl, jump_type);
}

static void EmitInlineWriteFallbackFastPath(BlockOfCode& code, const A64::UserConfig& conf,
                                            size_t bitsize, int vaddr_idx, int value_idx,
                                            bool value_is_xmm) {
    if (vaddr_idx == 14 || (!value_is_xmm && value_idx == 14)) {
        return;
    }
    int scratch_idx = -1;
    for (int idx : {0, 1, 2, 3}) {
        if (idx != vaddr_idx && (value_is_xmm || idx != value_idx)) {
            scratch_idx = idx;
            break;
        }
    }
    ASSERT(scratch_idx >= 0);
    const Xbyak::Reg64 t{scratch_idx};
    const Xbyak::Reg64 vaddr{vaddr_idx};
    Xbyak::Label slow;
    code.push(t);
    const size_t bytes = bitsize / CHAR_BIT;
    if (bytes > 1) {
        code.mov(t.cvt32(), vaddr.cvt32());
        code.and_(t.cvt32(), u32(page_table_const_mask));
        code.cmp(t.cvt32(), u32(page_table_const_size - bytes));
        code.ja(slow);
    }
    EmitA64PageTableLookupToReg(code, conf, t, vaddr, slow, Xbyak::CodeGenerator::T_AUTO);
    const auto dest = t + vaddr;
    if (value_is_xmm && (bitsize == 32 || bitsize == 64)) {
        if (bitsize == 32) {
            EmitWriteMemoryMovXmm<32>(code, dest, value_idx);
        } else {
            EmitWriteMemoryMovXmm<64>(code, dest, value_idx);
        }
    } else {
        switch (bitsize) {
        case 8:   EmitWriteMemoryMov<8>(code, dest, value_idx, false); break;
        case 16:  EmitWriteMemoryMov<16>(code, dest, value_idx, false); break;
        case 32:  EmitWriteMemoryMov<32>(code, dest, value_idx, false); break;
        case 64:  EmitWriteMemoryMov<64>(code, dest, value_idx, false); break;
        case 128: EmitWriteMemoryMov<128>(code, dest, value_idx, false); break;
        default: UNREACHABLE();
        }
    }
    code.pop(t);
    code.lea(rsp, ptr[rsp + 8]);
    code.popfq();
    code.ret();
    code.L(slow);
    code.pop(t);
}

static bool UseInlineWriteFallback(const A64::UserConfig& conf) {
    static const bool inline_write_fallback_env = [] {
        const char* v = std::getenv("EDEN_NX2_INLINE_WRITE_FALLBACK");
        return v == nullptr || v[0] != '0';
    }();
    return inline_write_fallback_env && CanInlineA64PageTableLookup(conf);
}

void (*A64EmitX64::EmitReadFallbackStub(bool ordered, size_t bitsize, int vaddr_idx, int value_idx))() {
    ASSERT(vaddr_idx != 4 && vaddr_idx != 13 && vaddr_idx != 14 && vaddr_idx != 15);
    code.align();
    const auto fn = code.getCurr<void (*)()>();
    if (bitsize == 128) {
        ASSERT(value_idx >= 1 && value_idx <= 15);
        if (!ordered) {
            code.pushfq();
            code.lea(rsp, ptr[rsp - 8]);
        }
        ABI_PushCallerSaveRegistersAndAdjustStackExcept(code, HostLocXmmIdx(value_idx));
        if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
            code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
        }
        if (ordered) {
            code.mfence();
        }
        code.call(memory_read_128);
        if (value_idx != 1) {
            code.movaps(Xbyak::Xmm{value_idx}, xmm1);
        }
        ABI_PopCallerSaveRegistersAndAdjustStackExcept(code, HostLocXmmIdx(value_idx));
        if (!ordered) {
            code.lea(rsp, ptr[rsp + 8]);
            code.popfq();
        }
        code.ret();
        PerfMapRegister(fn, code.getCurr(), "a64_read_fallback_128");
        return fn;
    }

    ASSERT(value_idx != 4 && value_idx != 13 && value_idx != 14 && value_idx != 15);
    const ArgCallback callback = Devirtualize<&A64::UserCallbacks::MemoryRead>(conf.callbacks);
    if (!ordered) {
        code.pushfq();
        code.lea(rsp, ptr[rsp - 8]);
    }
    ABI_PushCallerSaveRegistersAndAdjustStackExcept(code, HostLocRegIdx(value_idx));
    // params = { this, vaddr, size }
    if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
        code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
    }
    code.mov(code.ABI_PARAM3, bitsize / CHAR_BIT);
    if (ordered) code.mfence();
    callback.EmitCall(code);
    if (value_idx != code.ABI_RETURN.getIdx()) {
        code.mov(Xbyak::Reg64{value_idx}, code.ABI_RETURN);
    }
    ABI_PopCallerSaveRegistersAndAdjustStackExcept(code, HostLocRegIdx(value_idx));
    code.ZeroExtendFrom(bitsize, Xbyak::Reg64{value_idx});
    if (!ordered) {
        code.lea(rsp, ptr[rsp + 8]);
        code.popfq();
    }
    code.ret();
    PerfMapRegister(fn, code.getCurr(), fmt::format("a64_read_fallback_{}", bitsize));
    return fn;
}

void (*A64EmitX64::EmitWriteFallbackStub(bool ordered, size_t bitsize, int vaddr_idx, int value_idx))() {
    ASSERT(vaddr_idx != 4 && vaddr_idx != 13 && vaddr_idx != 14 && vaddr_idx != 15);
    const bool use_inline_write_fallback = UseInlineWriteFallback(conf);
    code.align();
    const auto fn = code.getCurr<void (*)()>();
    if (bitsize == 128) {
        ASSERT(value_idx >= 1 && value_idx <= 15);
        if (!ordered) {
            code.pushfq();
            code.lea(rsp, ptr[rsp - 8]);
            if (use_inline_write_fallback) {
                EmitInlineWriteFallbackFastPath(code, conf, 128, vaddr_idx, value_idx, true);
            }
        }
        ABI_PushCallerSaveRegistersAndAdjustStack(code);
        if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
            code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
        }
        if (value_idx != 1) {
            code.movaps(xmm1, Xbyak::Xmm{value_idx});
        }
        code.call(memory_write_128);
        if (ordered) {
            code.mfence();
        }
        ABI_PopCallerSaveRegistersAndAdjustStack(code);
        if (!ordered) {
            code.lea(rsp, ptr[rsp + 8]);
            code.popfq();
        }
        code.ret();
        PerfMapRegister(fn, code.getCurr(), "a64_write_fallback_128");
        return fn;
    }

    ASSERT(value_idx != 4 && value_idx != 13 && value_idx != 14 && value_idx != 15);
    const ArgCallback callback = [&] {
        switch (bitsize) {
        case 8: return Devirtualize<&A64::UserCallbacks::MemoryWrite8>(conf.callbacks);
        case 16: return Devirtualize<&A64::UserCallbacks::MemoryWrite16>(conf.callbacks);
        case 32: return Devirtualize<&A64::UserCallbacks::MemoryWrite32>(conf.callbacks);
        case 64: return Devirtualize<&A64::UserCallbacks::MemoryWrite64>(conf.callbacks);
        default: UNREACHABLE();
        }
    }();
    if (!ordered) {
        code.pushfq();
        code.lea(rsp, ptr[rsp - 8]);
        if (use_inline_write_fallback) {
            EmitInlineWriteFallbackFastPath(code, conf, bitsize, vaddr_idx, value_idx, false);
        }
    }
    ABI_PushCallerSaveRegistersAndAdjustStack(code);
    // params = { this, vaddr, value }
    if (vaddr_idx == code.ABI_PARAM3.getIdx() && value_idx == code.ABI_PARAM2.getIdx()) {
        code.xchg(code.ABI_PARAM2, code.ABI_PARAM3);
    } else if (vaddr_idx == code.ABI_PARAM3.getIdx()) {
        code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
        if (value_idx != code.ABI_PARAM3.getIdx()) {
            code.mov(code.ABI_PARAM3, Xbyak::Reg64{value_idx});
        }
    } else {
        if (value_idx != code.ABI_PARAM3.getIdx()) {
            code.mov(code.ABI_PARAM3, Xbyak::Reg64{value_idx});
        }
        if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
            code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
        }
    }
    code.ZeroExtendFrom(bitsize, code.ABI_PARAM3);
    callback.EmitCall(code);
    if (ordered) code.mfence();
    ABI_PopCallerSaveRegistersAndAdjustStack(code);
    if (!ordered) {
        code.lea(rsp, ptr[rsp + 8]);
        code.popfq();
    }
    code.ret();
    PerfMapRegister(fn, code.getCurr(), fmt::format("a64_write_fallback_{}", bitsize));
    return fn;
}

void (*A64EmitX64::EmitExclusiveWriteFallbackStub([[maybe_unused]] bool ordered, size_t bitsize, int vaddr_idx, int value_idx))() {
    ASSERT(vaddr_idx != 4 && vaddr_idx != 13 && vaddr_idx != 14 && vaddr_idx != 15);
    code.align();
    const auto fn = code.getCurr<void (*)()>();
    if (bitsize == 128) {
        ASSERT(value_idx >= 1 && value_idx <= 15);
        ABI_PushCallerSaveRegistersAndAdjustStackExcept(code, HostLoc::RAX);
        // Copy value_idx -> xmm1 BEFORE overwriting xmm2 with expected (handles value_idx == 2).
        if (value_idx != 1) {
            code.movaps(xmm1, Xbyak::Xmm{value_idx});
        }
        if (code.HasHostFeature(HostFeature::SSE41)) {
            code.movq(xmm2, rax);
            code.pinsrq(xmm2, rdx, 1);
        } else {
            code.movq(xmm2, rax);
            code.movq(xmm0, rdx);
            code.punpcklqdq(xmm2, xmm0);
        }
        if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
            code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
        }
        code.call(memory_exclusive_write_128);
        ABI_PopCallerSaveRegistersAndAdjustStackExcept(code, HostLoc::RAX);
        code.ret();
        PerfMapRegister(fn, code.getCurr(), "a64_exclusive_write_fallback_128");
        return fn;
    }

    ASSERT(value_idx != 4 && value_idx != 13 && value_idx != 14 && value_idx != 15);
    const ArgCallback callback = [&] {
        switch (bitsize) {
        case 8: return Devirtualize<&A64::UserCallbacks::MemoryWriteExclusive8>(conf.callbacks);
        case 16: return Devirtualize<&A64::UserCallbacks::MemoryWriteExclusive16>(conf.callbacks);
        case 32: return Devirtualize<&A64::UserCallbacks::MemoryWriteExclusive32>(conf.callbacks);
        case 64: return Devirtualize<&A64::UserCallbacks::MemoryWriteExclusive64>(conf.callbacks);
        default: UNREACHABLE();
        }
    }();
    ABI_PushCallerSaveRegistersAndAdjustStackExcept(code, HostLoc::RAX);
    if (vaddr_idx == code.ABI_PARAM3.getIdx() && value_idx == code.ABI_PARAM2.getIdx()) {
        code.xchg(code.ABI_PARAM2, code.ABI_PARAM3);
    } else if (vaddr_idx == code.ABI_PARAM3.getIdx()) {
        code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
        if (value_idx != code.ABI_PARAM3.getIdx()) {
            code.mov(code.ABI_PARAM3, Xbyak::Reg64{value_idx});
        }
    } else {
        if (value_idx != code.ABI_PARAM3.getIdx()) {
            code.mov(code.ABI_PARAM3, Xbyak::Reg64{value_idx});
        }
        if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
            code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
        }
    }
    code.ZeroExtendFrom(bitsize, code.ABI_PARAM3);
    code.mov(code.ABI_PARAM4, rax);
    code.ZeroExtendFrom(bitsize, code.ABI_PARAM4);
    callback.EmitCall(code);
    ABI_PopCallerSaveRegistersAndAdjustStackExcept(code, HostLoc::RAX);
    code.ret();
    PerfMapRegister(fn, code.getCurr(), fmt::format("a64_exclusive_write_fallback_{}", bitsize));
    return fn;
}

void (*A64EmitX64::EmitReadFallbackXmmStub(size_t bitsize, int vaddr_idx, int value_idx))() {
    ASSERT((bitsize == 32 || bitsize == 64) && value_idx >= 1 && value_idx <= 15);
    ASSERT(vaddr_idx != 4 && vaddr_idx != 13 && vaddr_idx != 14 && vaddr_idx != 15);
    const ArgCallback read_cb = Devirtualize<&A64::UserCallbacks::MemoryRead>(conf.callbacks);
    code.align();
    const auto fn = code.getCurr<void (*)()>();
    code.pushfq();
    code.lea(rsp, ptr[rsp - 8]);
    ABI_PushCallerSaveRegistersAndAdjustStackExcept(code, HostLocXmmIdx(value_idx));
    // params = { this, vaddr, size }
    if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
        code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
    }
    code.mov(code.ABI_PARAM3, bitsize / CHAR_BIT);
    read_cb.EmitCall(code);
    if (bitsize == 32) {
        if (code.HasHostFeature(HostFeature::AVX)) {
            code.vmovd(Xbyak::Xmm{value_idx}, code.ABI_RETURN.cvt32());
        } else {
            code.movd(Xbyak::Xmm{value_idx}, code.ABI_RETURN.cvt32());
        }
    } else {
        if (code.HasHostFeature(HostFeature::AVX)) {
            code.vmovq(Xbyak::Xmm{value_idx}, code.ABI_RETURN);
        } else {
            code.movq(Xbyak::Xmm{value_idx}, code.ABI_RETURN);
        }
    }
    ABI_PopCallerSaveRegistersAndAdjustStackExcept(code, HostLocXmmIdx(value_idx));
    code.lea(rsp, ptr[rsp + 8]);
    code.popfq();
    code.ret();
    PerfMapRegister(fn, code.getCurr(), fmt::format("a64_read_fallback_xmm_{}", bitsize));
    return fn;
}

void (*A64EmitX64::EmitWriteFallbackXmmStub(size_t bitsize, int vaddr_idx, int value_idx))() {
    ASSERT((bitsize == 32 || bitsize == 64) && value_idx >= 1 && value_idx <= 15);
    ASSERT(vaddr_idx != 4 && vaddr_idx != 13 && vaddr_idx != 14 && vaddr_idx != 15);
    const bool use_inline_write_fallback = UseInlineWriteFallback(conf);
    const ArgCallback write_cb = bitsize == 32
        ? Devirtualize<&A64::UserCallbacks::MemoryWrite32>(conf.callbacks)
        : Devirtualize<&A64::UserCallbacks::MemoryWrite64>(conf.callbacks);
    code.align();
    const auto fn = code.getCurr<void (*)()>();
    code.pushfq();
    code.lea(rsp, ptr[rsp - 8]);
    if (use_inline_write_fallback) {
        EmitInlineWriteFallbackFastPath(code, conf, bitsize, vaddr_idx, value_idx, true);
    }
    ABI_PushCallerSaveRegistersAndAdjustStack(code);
    // params = { this, vaddr, value }
    if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
        code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
    }
    if (bitsize == 32) {
        if (code.HasHostFeature(HostFeature::AVX)) {
            code.vmovd(code.ABI_PARAM3.cvt32(), Xbyak::Xmm{value_idx});
        } else {
            code.movd(code.ABI_PARAM3.cvt32(), Xbyak::Xmm{value_idx});
        }
    } else {
        if (code.HasHostFeature(HostFeature::AVX)) {
            code.vmovq(code.ABI_PARAM3, Xbyak::Xmm{value_idx});
        } else {
            code.movq(code.ABI_PARAM3, Xbyak::Xmm{value_idx});
        }
    }
    write_cb.EmitCall(code);
    ABI_PopCallerSaveRegistersAndAdjustStack(code);
    code.lea(rsp, ptr[rsp + 8]);
    code.popfq();
    code.ret();
    PerfMapRegister(fn, code.getCurr(), fmt::format("a64_write_fallback_xmm_{}", bitsize));
    return fn;
}

void (*A64EmitX64::GetReadFallback(bool ordered, size_t bitsize, int vaddr_idx, int value_idx))() {
    const auto key = std::make_tuple(ordered, bitsize, vaddr_idx, value_idx);
    if (const auto it = read_fallbacks.find(key); it != read_fallbacks.end()) {
        return it->second;
    }
    ASSERT(code.HasFarCode() && !code.IsInFarCode());
    code.SwitchToFarCode();
    code.EnsureMemoryCommitted(1024);
    const auto fn = EmitReadFallbackStub(ordered, bitsize, vaddr_idx, value_idx);
    code.SwitchToNearCode();
    read_fallbacks.emplace(key, fn);
    return fn;
}

void (*A64EmitX64::GetWriteFallback(bool ordered, size_t bitsize, int vaddr_idx, int value_idx))() {
    const auto key = std::make_tuple(ordered, bitsize, vaddr_idx, value_idx);
    if (const auto it = write_fallbacks.find(key); it != write_fallbacks.end()) {
        return it->second;
    }
    ASSERT(code.HasFarCode() && !code.IsInFarCode());
    code.SwitchToFarCode();
    code.EnsureMemoryCommitted(1024);
    const auto fn = EmitWriteFallbackStub(ordered, bitsize, vaddr_idx, value_idx);
    code.SwitchToNearCode();
    write_fallbacks.emplace(key, fn);
    return fn;
}

void (*A64EmitX64::GetReadFallbackXmm(size_t bitsize, int vaddr_idx, int value_idx))() {
    const auto key = std::make_tuple(bitsize, vaddr_idx, value_idx);
    if (const auto it = read_fallbacks_xmm.find(key); it != read_fallbacks_xmm.end()) {
        return it->second;
    }
    ASSERT(code.HasFarCode() && !code.IsInFarCode());
    code.SwitchToFarCode();
    code.EnsureMemoryCommitted(1024);
    const auto fn = EmitReadFallbackXmmStub(bitsize, vaddr_idx, value_idx);
    code.SwitchToNearCode();
    read_fallbacks_xmm.emplace(key, fn);
    return fn;
}

void (*A64EmitX64::GetWriteFallbackXmm(size_t bitsize, int vaddr_idx, int value_idx))() {
    const auto key = std::make_tuple(bitsize, vaddr_idx, value_idx);
    if (const auto it = write_fallbacks_xmm.find(key); it != write_fallbacks_xmm.end()) {
        return it->second;
    }
    ASSERT(code.HasFarCode() && !code.IsInFarCode());
    code.SwitchToFarCode();
    code.EnsureMemoryCommitted(1024);
    const auto fn = EmitWriteFallbackXmmStub(bitsize, vaddr_idx, value_idx);
    code.SwitchToNearCode();
    write_fallbacks_xmm.emplace(key, fn);
    return fn;
}

void (*A64EmitX64::GetExclusiveWriteFallback(bool ordered, size_t bitsize, int vaddr_idx, int value_idx))() {
    const auto key = std::make_tuple(ordered, bitsize, vaddr_idx, value_idx);
    if (const auto it = exclusive_write_fallbacks.find(key); it != exclusive_write_fallbacks.end()) {
        return it->second;
    }
    ASSERT(code.HasFarCode() && !code.IsInFarCode());
    code.SwitchToFarCode();
    code.EnsureMemoryCommitted(1024);
    const auto fn = EmitExclusiveWriteFallbackStub(ordered, bitsize, vaddr_idx, value_idx);
    code.SwitchToNearCode();
    exclusive_write_fallbacks.emplace(key, fn);
    return fn;
}

void A64EmitX64::GenFastmemFallbacks() {
    if (code.HasFarCode()) {
        // Emit fastmem fallback stubs lazily on demand into far_code so unused stubs never
        // inflate prelude commit size or pollute prelude iTLB entries.
        return;
    }

    const std::initializer_list<int> idxes{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    for (auto const ordered : {false, true}) {
        for (auto const vaddr_idx : idxes) {
            if (vaddr_idx == 4 || vaddr_idx == 13 || vaddr_idx == 14 || vaddr_idx == 15) {
                continue;
            }
            code.EnsureMemoryCommitted(256 * 1024);

            for (int value_idx : idxes) {
                if (value_idx >= 1) {
                    read_fallbacks[std::make_tuple(ordered, size_t{128}, vaddr_idx, value_idx)] =
                        EmitReadFallbackStub(ordered, 128, vaddr_idx, value_idx);
                    write_fallbacks[std::make_tuple(ordered, size_t{128}, vaddr_idx, value_idx)] =
                        EmitWriteFallbackStub(ordered, 128, vaddr_idx, value_idx);
                    exclusive_write_fallbacks[std::make_tuple(ordered, size_t{128}, vaddr_idx, value_idx)] =
                        EmitExclusiveWriteFallbackStub(ordered, 128, vaddr_idx, value_idx);
                }

                if (value_idx == 4 || value_idx == 13 || value_idx == 14 || value_idx == 15) {
                    continue;
                }

                for (const size_t bitsize : {size_t{8}, size_t{16}, size_t{32}, size_t{64}}) {
                    read_fallbacks[std::make_tuple(ordered, bitsize, vaddr_idx, value_idx)] =
                        EmitReadFallbackStub(ordered, bitsize, vaddr_idx, value_idx);
                    write_fallbacks[std::make_tuple(ordered, bitsize, vaddr_idx, value_idx)] =
                        EmitWriteFallbackStub(ordered, bitsize, vaddr_idx, value_idx);
                    exclusive_write_fallbacks[std::make_tuple(ordered, bitsize, vaddr_idx, value_idx)] =
                        EmitExclusiveWriteFallbackStub(ordered, bitsize, vaddr_idx, value_idx);
                }
            }
        }
    }

    if (conf.fastmem_pointer || conf.page_table) {
        for (auto const vaddr_idx : idxes) {
            if (vaddr_idx == 4 || vaddr_idx == 13 || vaddr_idx == 14 || vaddr_idx == 15) {
                continue;
            }
            code.EnsureMemoryCommitted(256 * 1024);
            for (int value_idx : idxes) {
                if (value_idx < 1) {
                    continue;
                }
                for (const size_t bitsize : {size_t{32}, size_t{64}}) {
                    read_fallbacks_xmm[std::make_tuple(bitsize, vaddr_idx, value_idx)] =
                        EmitReadFallbackXmmStub(bitsize, vaddr_idx, value_idx);
                    write_fallbacks_xmm[std::make_tuple(bitsize, vaddr_idx, value_idx)] =
                        EmitWriteFallbackXmmStub(bitsize, vaddr_idx, value_idx);
                }
            }
        }
    }
}

#define Axx A64
#include "dynarmic/backend/x64/emit_x64_memory.cpp.inc"
#undef Axx

void A64EmitX64::EmitA64ReadMemory8(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryRead<8, &A64::UserCallbacks::MemoryRead>(ctx, inst);
}

void A64EmitX64::EmitA64ReadMemory16(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryRead<16, &A64::UserCallbacks::MemoryRead>(ctx, inst);
}

void A64EmitX64::EmitA64ReadMemory32(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryRead<32, &A64::UserCallbacks::MemoryRead>(ctx, inst);
}

void A64EmitX64::EmitA64ReadMemory64(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryRead<64, &A64::UserCallbacks::MemoryRead>(ctx, inst);
}

void A64EmitX64::EmitA64ReadMemory128(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.HasOptimization(OptimizationFlag::ConstProp) && !conf.check_halt_on_memory_access &&
        inst->GetArg(1).IsImmediate()) {
        const IR::AccType acctype = inst->GetArg(2).GetAccType();
        const bool unordered = acctype == IR::AccType::NORMAL || acctype == IR::AccType::VEC ||
                               acctype == IR::AccType::STREAM || acctype == IR::AccType::VECSTREAM ||
                               acctype == IR::AccType::UNPRIV;
        const u64 vaddr = inst->GetArg(1).GetU64();
        if (unordered && (vaddr + 15) >= vaddr &&
            conf.callbacks->IsReadOnlyMemory(vaddr) && conf.callbacks->IsReadOnlyMemory(vaddr + 15)) {
            const bool flags_live = code.nzcv_live_pos != nullptr && code.nzcv_live_pos == code.getCurr();
            const bool fp_flags_live = code.nzcv_fp_live_pos != nullptr && code.nzcv_fp_live_pos == code.getCurr();
            (void)ctx.reg_alloc.GetArgumentInfo(inst);
            const A64::Vector vec = conf.callbacks->MemoryRead128(vaddr);
            const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm(code);
            if (vec[0] == 0 && vec[1] == 0) {
                if (code.HasHostFeature(HostFeature::AVX)) {
                    code.vpxor(result, result, result);
                } else {
                    code.pxor(result, result);
                }
            } else {
                if (code.HasHostFeature(HostFeature::AVX)) {
                    code.vmovaps(result, code.Const(xword, vec[0], vec[1]));
                } else {
                    code.movaps(result, code.Const(xword, vec[0], vec[1]));
                }
            }
            ctx.reg_alloc.DefineValue(code, inst, result);
            if (flags_live) code.nzcv_live_pos = code.getCurr();
            if (fp_flags_live) code.nzcv_fp_live_pos = code.getCurr();
            return;
        }
    }
    EmitMemoryRead<128, &A64::UserCallbacks::MemoryRead128>(ctx, inst);
}

void A64EmitX64::EmitA64WriteMemory8(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryWrite<8, &A64::UserCallbacks::MemoryWrite>(ctx, inst);
}

void A64EmitX64::EmitA64WriteMemory16(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryWrite<16, &A64::UserCallbacks::MemoryWrite>(ctx, inst);
}

void A64EmitX64::EmitA64WriteMemory32(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryWrite<32, &A64::UserCallbacks::MemoryWrite>(ctx, inst);
}

void A64EmitX64::EmitA64WriteMemory64(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryWrite<64, &A64::UserCallbacks::MemoryWrite>(ctx, inst);
}

void A64EmitX64::EmitA64WriteMemory128(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryWrite<128, &A64::UserCallbacks::MemoryWrite>(ctx, inst);
}

void A64EmitX64::EmitA64ClearExclusive(A64EmitContext&, IR::Inst*) {
    code.mov(code.byte[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, exclusive_state))], u8(0));
}

void A64EmitX64::EmitA64ExclusiveReadMemory8(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveReadMemoryInline<8, &A64::UserCallbacks::MemoryRead>(ctx, inst);
    } else {
        EmitExclusiveReadMemory<8, &A64::UserCallbacks::MemoryRead>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveReadMemory16(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveReadMemoryInline<16, &A64::UserCallbacks::MemoryRead>(ctx, inst);
    } else {
        EmitExclusiveReadMemory<16, &A64::UserCallbacks::MemoryRead>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveReadMemory32(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveReadMemoryInline<32, &A64::UserCallbacks::MemoryRead>(ctx, inst);
    } else {
        EmitExclusiveReadMemory<32, &A64::UserCallbacks::MemoryRead>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveReadMemory64(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveReadMemoryInline<64, &A64::UserCallbacks::MemoryRead>(ctx, inst);
    } else {
        EmitExclusiveReadMemory<64, &A64::UserCallbacks::MemoryRead>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveReadMemory128(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveReadMemoryInline<128, &A64::UserCallbacks::MemoryRead128>(ctx, inst);
    } else {
        EmitExclusiveReadMemory<128, &A64::UserCallbacks::MemoryRead128>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveWriteMemory8(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveWriteMemoryInline<8, &A64::UserCallbacks::MemoryWriteExclusive8>(ctx, inst);
    } else {
        EmitExclusiveWriteMemory<8, &A64::UserCallbacks::MemoryWriteExclusive8>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveWriteMemory16(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveWriteMemoryInline<16, &A64::UserCallbacks::MemoryWriteExclusive16>(ctx, inst);
    } else {
        EmitExclusiveWriteMemory<16, &A64::UserCallbacks::MemoryWriteExclusive16>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveWriteMemory32(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveWriteMemoryInline<32, &A64::UserCallbacks::MemoryWriteExclusive32>(ctx, inst);
    } else {
        EmitExclusiveWriteMemory<32, &A64::UserCallbacks::MemoryWriteExclusive32>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveWriteMemory64(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveWriteMemoryInline<64, &A64::UserCallbacks::MemoryWriteExclusive64>(ctx, inst);
    } else {
        EmitExclusiveWriteMemory<64, &A64::UserCallbacks::MemoryWriteExclusive64>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveWriteMemory128(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveWriteMemoryInline<128, &A64::UserCallbacks::MemoryWriteExclusive128>(ctx, inst);
    } else {
        EmitExclusiveWriteMemory<128, &A64::UserCallbacks::MemoryWriteExclusive128>(ctx, inst);
    }
}

namespace {

template<std::size_t bitsize, A64EmitX64::AtomicOp op>
u64 AtomicMemoryFallback(A64::UserCallbacks* cb, A64::VAddr vaddr, u64 arg1, u64 arg2) {
    using T = mcl::unsigned_integer_of_size<bitsize>;
    auto write_exclusive = [cb, vaddr](T val, T exp) -> bool {
        if constexpr (bitsize == 8) {
            return cb->MemoryWriteExclusive8(vaddr, val, exp);
        } else if constexpr (bitsize == 16) {
            return cb->MemoryWriteExclusive16(vaddr, val, exp);
        } else if constexpr (bitsize == 32) {
            return cb->MemoryWriteExclusive32(vaddr, val, exp);
        } else {
            return cb->MemoryWriteExclusive64(vaddr, val, exp);
        }
    };
    auto compute_next = [arg1](T old) -> T {
        const T rhs = static_cast<T>(arg1);
        if constexpr (op == A64EmitX64::AtomicOp::Add) {
            return static_cast<T>(old + rhs);
        } else if constexpr (op == A64EmitX64::AtomicOp::Swap) {
            return rhs;
        } else if constexpr (op == A64EmitX64::AtomicOp::Clear) {
            return static_cast<T>(old & static_cast<T>(~rhs));
        } else if constexpr (op == A64EmitX64::AtomicOp::Set) {
            return static_cast<T>(old | rhs);
        } else if constexpr (op == A64EmitX64::AtomicOp::Eor) {
            return static_cast<T>(old ^ rhs);
        } else {
            return old;
        }
    };

    // Loop until the exclusive write succeeds: a CAS failure with a changed value is contention
    // and must never degrade into a plain read-modify-write. Only a write that keeps failing while
    // memory does not change is a non-memory failure (debugger watchpoint or unmapped page: the
    // callback halts the JIT); then fall back to a plain write, which applies the update unless that
    // same check rejects it too.
    T prev_old{};
    unsigned unchanged_failures = 0;
    for (bool first = true;; first = false) {
        const T old = static_cast<T>(cb->MemoryRead(vaddr, sizeof(T)));
        if constexpr (op == A64EmitX64::AtomicOp::CompareAndSwap) {
            const T expected = static_cast<T>(arg1);
            const T desired = static_cast<T>(arg2);
            if (old != expected) {
                return static_cast<u64>(old);
            }
            if (write_exclusive(desired, old)) {
                return static_cast<u64>(old);
            }
        } else {
            const T next = compute_next(old);
            if (write_exclusive(next, old)) {
                return static_cast<u64>(old);
            }
        }
        if (!first && old == prev_old) {
            if (++unchanged_failures >= 256) {
                // MemoryWriteExclusive always returned false without memory changing
                // (e.g. debugger watchpoint abort or unimplemented exclusive callback).
                if constexpr (op == A64EmitX64::AtomicOp::CompareAndSwap) {
                    if (old == static_cast<T>(arg1)) {
                        cb->MemoryWrite(vaddr, static_cast<u64>(static_cast<T>(arg2)), sizeof(T));
                    }
                } else {
                    cb->MemoryWrite(vaddr, static_cast<u64>(compute_next(old)), sizeof(T));
                }
                return static_cast<u64>(old);
            }
        } else {
            unchanged_failures = 0;
        }
        prev_old = old;
    }
}

}  // namespace

template<std::size_t bitsize, A64EmitX64::AtomicOp op>
void A64EmitX64::EmitAtomicMemoryOp(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool need_result = inst->HasUses();
    const auto fastmem_marker = ShouldFastmem(ctx, inst);
    const std::optional<s32> disp = args[1].IsImmediate() ? std::nullopt : code.FoldedAddressDisp(args[1].GetInst());

    auto invalidate_flags = [this] {
        code.nzcv_live_pos = nullptr;
        code.nzcv_flags_pos = nullptr;
        code.nzcv_fp_live_pos = nullptr;
        code.nzcv_fp_flags_pos = nullptr;
        code.nzcv_fp_cmp_arg0 = nullptr;
        code.nzcv_fp_cmp_arg1 = nullptr;
        code.nzcv_fp_cmp_arg1_is_zero = false;
        code.nzcv_fp_cmp_fsize = 0;
        code.nzcv_fp_cmp_xmm_a = -1;
        code.nzcv_fp_cmp_xmm_b = -1;
        code.nzcv_fp_clobbered_xmms = 0xFFFFu;
    };

    if (!fastmem_marker || conf.fastmem_address_space_bits != 64) {
        if constexpr (op == AtomicOp::CompareAndSwap) {
            ctx.reg_alloc.HostCall(code, need_result ? inst : nullptr, {}, args[1], args[2], args[3]);
        } else {
            ctx.reg_alloc.HostCall(code, need_result ? inst : nullptr, {}, args[1], args[2]);
        }
        if (disp) {
            code.lea(code.ABI_PARAM2, code.ptr[code.ABI_PARAM2 + FoldedDisp(*disp)]);
        }
        code.mov(code.ABI_PARAM1, std::bit_cast<u64>(conf.callbacks));
        code.CallFunction(&AtomicMemoryFallback<bitsize, op>);
        EmitCheckMemoryAbort(ctx, inst);
        invalidate_flags();
        return;
    }

    auto emit_cold_stub = [this, need_result, disp](Xbyak::Reg64 vaddr, Xbyak::Reg64 arg1,
                                                    Xbyak::Reg64 arg2, bool has_arg2,
                                                    Xbyak::Reg64 dst_reg, bool invert_arg1) -> void (*)() {
        code.align();
        const auto stub = code.getCurr<void (*)()>();
        if (need_result) {
            ABI_PushCallerSaveRegistersAndAdjustStackExcept(code, HostLocRegIdx(dst_reg.getIdx()));
        } else {
            ABI_PushCallerSaveRegistersAndAdjustStack(code);
        }
        // Push/pop avoids any register-aliasing hazard with ABI_PARAM1..4 on Win64 & SysV.
        code.push(vaddr);
        code.push(arg1);
        if (has_arg2) {
            code.push(arg2);
            code.pop(code.ABI_PARAM4);
        }
        code.pop(code.ABI_PARAM3);
        code.pop(code.ABI_PARAM2);
        if (disp) {
            code.lea(code.ABI_PARAM2, code.ptr[code.ABI_PARAM2 + FoldedDisp(*disp)]);
        }
        if (invert_arg1) {
            code.not_(code.ABI_PARAM3);
        }
        code.mov(code.ABI_PARAM1, std::bit_cast<u64>(conf.callbacks));
        code.CallFunction(&AtomicMemoryFallback<bitsize, op>);
        if (need_result && dst_reg.getIdx() != code.ABI_RETURN.getIdx()) {
            code.mov(dst_reg, code.ABI_RETURN);
        }
        if (need_result) {
            ABI_PopCallerSaveRegistersAndAdjustStackExcept(code, HostLocRegIdx(dst_reg.getIdx()));
        } else {
            ABI_PopCallerSaveRegistersAndAdjustStack(code);
        }
        code.ret();
        return stub;
    };

    auto make_mem = [disp](Xbyak::Reg64 vaddr) -> Xbyak::RegExp {
        return disp ? (r13 + vaddr + FoldedDisp(*disp)) : (r13 + vaddr);
    };

    if constexpr (op == AtomicOp::CompareAndSwap) {
        // Allocate fixed RAX before unconstrained GPRs so RegAlloc never deadlocks when expected == vaddr.
        ctx.reg_alloc.UseScratch(code, args[2], HostLoc::RAX);
        const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseGpr(code, args[1]);
        const Xbyak::Reg64 desired = ctx.reg_alloc.UseGpr(code, args[3]);
        const auto mem_addr = make_mem(vaddr);
        const auto location = code.getCurr();
        code.lock();
        if constexpr (bitsize == 8) {
            code.cmpxchg(code.byte[mem_addr], desired.cvt8());
        } else if constexpr (bitsize == 16) {
            code.cmpxchg(word[mem_addr], desired.cvt16());
        } else if constexpr (bitsize == 32) {
            code.cmpxchg(dword[mem_addr], desired.cvt32());
        } else {
            code.cmpxchg(qword[mem_addr], desired);
        }
        const auto resume = code.getCurr();
        if (need_result) {
            if constexpr (bitsize == 8) {
                code.movzx(eax, code.al);
            } else if constexpr (bitsize == 16) {
                code.movzx(eax, code.ax);
            }
            ctx.reg_alloc.DefineValue(code, inst, rax);
        }
        ColdEmits(code, ctx).emplace_back([this, emit_cold_stub, vaddr, desired, location, resume, fastmem_marker] {
            const auto stub = emit_cold_stub(vaddr, rax, desired, true, rax, false);
            AddFastmemPatch(location, resume, stub, *fastmem_marker, conf.recompile_on_exclusive_fastmem_failure);
        });
    } else if constexpr (op == AtomicOp::Add) {
        if (!need_result) {
            const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseGpr(code, args[1]);
            const Xbyak::Reg64 rhs = ctx.reg_alloc.UseGpr(code, args[2]);
            const auto mem_addr = make_mem(vaddr);
            const auto location = code.getCurr();
            code.lock();
            if constexpr (bitsize == 8) {
                code.add(code.byte[mem_addr], rhs.cvt8());
            } else if constexpr (bitsize == 16) {
                code.add(word[mem_addr], rhs.cvt16());
            } else if constexpr (bitsize == 32) {
                code.add(dword[mem_addr], rhs.cvt32());
            } else {
                code.add(qword[mem_addr], rhs);
            }
            const auto resume = code.getCurr();
            ColdEmits(code, ctx).emplace_back([this, emit_cold_stub, vaddr, rhs, location, resume, fastmem_marker] {
                const auto stub = emit_cold_stub(vaddr, rhs, rax, false, rax, false);
                AddFastmemPatch(location, resume, stub, *fastmem_marker, conf.recompile_on_exclusive_fastmem_failure);
            });
        } else {
            const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseGpr(code, args[1]);
            const Xbyak::Reg64 val = ctx.reg_alloc.UseScratchGpr(code, args[2]);
            const auto mem_addr = make_mem(vaddr);
            const auto location = code.getCurr();
            code.lock();
            if constexpr (bitsize == 8) {
                code.xadd(code.byte[mem_addr], val.cvt8());
            } else if constexpr (bitsize == 16) {
                code.xadd(word[mem_addr], val.cvt16());
            } else if constexpr (bitsize == 32) {
                code.xadd(dword[mem_addr], val.cvt32());
            } else {
                code.xadd(qword[mem_addr], val);
            }
            const auto resume = code.getCurr();
            if constexpr (bitsize == 8) {
                code.movzx(val.cvt32(), val.cvt8());
            } else if constexpr (bitsize == 16) {
                code.movzx(val.cvt32(), val.cvt16());
            }
            ctx.reg_alloc.DefineValue(code, inst, val);
            ColdEmits(code, ctx).emplace_back([this, emit_cold_stub, vaddr, val, location, resume, fastmem_marker] {
                const auto stub = emit_cold_stub(vaddr, val, rax, false, val, false);
                AddFastmemPatch(location, resume, stub, *fastmem_marker, conf.recompile_on_exclusive_fastmem_failure);
            });
        }
    } else if constexpr (op == AtomicOp::Swap) {
        const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseGpr(code, args[1]);
        const Xbyak::Reg64 val = ctx.reg_alloc.UseScratchGpr(code, args[2]);
        const auto mem_addr = make_mem(vaddr);
        const auto location = code.getCurr();
        // xchg with a memory operand has an implicit LOCK prefix in x86-64.
        if constexpr (bitsize == 8) {
            code.xchg(code.byte[mem_addr], val.cvt8());
        } else if constexpr (bitsize == 16) {
            code.xchg(word[mem_addr], val.cvt16());
        } else if constexpr (bitsize == 32) {
            code.xchg(dword[mem_addr], val.cvt32());
        } else {
            code.xchg(qword[mem_addr], val);
        }
        const auto resume = code.getCurr();
        if (need_result) {
            if constexpr (bitsize == 8) {
                code.movzx(val.cvt32(), val.cvt8());
            } else if constexpr (bitsize == 16) {
                code.movzx(val.cvt32(), val.cvt16());
            }
            ctx.reg_alloc.DefineValue(code, inst, val);
        }
        ColdEmits(code, ctx).emplace_back([this, emit_cold_stub, vaddr, val, location, resume, fastmem_marker] {
            const auto stub = emit_cold_stub(vaddr, val, rax, false, val, false);
            AddFastmemPatch(location, resume, stub, *fastmem_marker, conf.recompile_on_exclusive_fastmem_failure);
        });
    } else {
        // AtomicClear / AtomicSet / AtomicEor
        if (!need_result) {
            const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseGpr(code, args[1]);
            const auto mem_addr = make_mem(vaddr);
            if constexpr (op == AtomicOp::Clear) {
                const Xbyak::Reg64 mask = ctx.reg_alloc.UseScratchGpr(code, args[2]);
                code.not_(mask);
                const auto location = code.getCurr();
                code.lock();
                if constexpr (bitsize == 8) {
                    code.and_(code.byte[mem_addr], mask.cvt8());
                } else if constexpr (bitsize == 16) {
                    code.and_(word[mem_addr], mask.cvt16());
                } else if constexpr (bitsize == 32) {
                    code.and_(dword[mem_addr], mask.cvt32());
                } else {
                    code.and_(qword[mem_addr], mask);
                }
                const auto resume = code.getCurr();
                ColdEmits(code, ctx).emplace_back([this, emit_cold_stub, vaddr, mask, location, resume, fastmem_marker] {
                    const auto stub = emit_cold_stub(vaddr, mask, rax, false, rax, true);
                    AddFastmemPatch(location, resume, stub, *fastmem_marker, conf.recompile_on_exclusive_fastmem_failure);
                });
            } else {
                const Xbyak::Reg64 rhs = ctx.reg_alloc.UseGpr(code, args[2]);
                const auto location = code.getCurr();
                code.lock();
                if constexpr (op == AtomicOp::Set) {
                    if constexpr (bitsize == 8) {
                        code.or_(code.byte[mem_addr], rhs.cvt8());
                    } else if constexpr (bitsize == 16) {
                        code.or_(word[mem_addr], rhs.cvt16());
                    } else if constexpr (bitsize == 32) {
                        code.or_(dword[mem_addr], rhs.cvt32());
                    } else {
                        code.or_(qword[mem_addr], rhs);
                    }
                } else {
                    if constexpr (bitsize == 8) {
                        code.xor_(code.byte[mem_addr], rhs.cvt8());
                    } else if constexpr (bitsize == 16) {
                        code.xor_(word[mem_addr], rhs.cvt16());
                    } else if constexpr (bitsize == 32) {
                        code.xor_(dword[mem_addr], rhs.cvt32());
                    } else {
                        code.xor_(qword[mem_addr], rhs);
                    }
                }
                const auto resume = code.getCurr();
                ColdEmits(code, ctx).emplace_back([this, emit_cold_stub, vaddr, rhs, location, resume, fastmem_marker] {
                    const auto stub = emit_cold_stub(vaddr, rhs, rax, false, rax, false);
                    AddFastmemPatch(location, resume, stub, *fastmem_marker, conf.recompile_on_exclusive_fastmem_failure);
                });
            }
        } else {
            // Allocate fixed RAX before unconstrained GPRs.
            ctx.reg_alloc.ScratchGpr(code, HostLoc::RAX);
            const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseGpr(code, args[1]);
            const Xbyak::Reg64 rhs = ctx.reg_alloc.UseGpr(code, args[2]);
            const Xbyak::Reg64 next = ctx.reg_alloc.ScratchGpr(code);
            const auto mem_addr = make_mem(vaddr);

            const auto load_loc = code.getCurr();
            if constexpr (bitsize == 8) {
                code.movzx(eax, code.byte[mem_addr]);
            } else if constexpr (bitsize == 16) {
                code.movzx(eax, word[mem_addr]);
            } else if constexpr (bitsize == 32) {
                code.mov(eax, dword[mem_addr]);
            } else {
                code.mov(rax, qword[mem_addr]);
            }

            Xbyak::Label loop;
            code.L(loop);
            if constexpr (op == AtomicOp::Clear) {
                if constexpr (bitsize == 64) {
                    if (code.HasHostFeature(HostFeature::BMI1)) {
                        code.andn(next, rhs, rax);
                    } else {
                        code.mov(next, rhs);
                        code.not_(next);
                        code.and_(next, rax);
                    }
                } else {
                    if (code.HasHostFeature(HostFeature::BMI1)) {
                        code.andn(next.cvt32(), rhs.cvt32(), eax);
                    } else {
                        code.mov(next.cvt32(), rhs.cvt32());
                        code.not_(next.cvt32());
                        code.and_(next.cvt32(), eax);
                    }
                }
            } else if constexpr (op == AtomicOp::Set) {
                if constexpr (bitsize == 64) {
                    code.mov(next, rax);
                    code.or_(next, rhs);
                } else {
                    code.mov(next.cvt32(), eax);
                    code.or_(next.cvt32(), rhs.cvt32());
                }
            } else {
                if constexpr (bitsize == 64) {
                    code.mov(next, rax);
                    code.xor_(next, rhs);
                } else {
                    code.mov(next.cvt32(), eax);
                    code.xor_(next.cvt32(), rhs.cvt32());
                }
            }

            const auto cmpxchg_loc = code.getCurr();
            code.lock();
            if constexpr (bitsize == 8) {
                code.cmpxchg(code.byte[mem_addr], next.cvt8());
            } else if constexpr (bitsize == 16) {
                code.cmpxchg(word[mem_addr], next.cvt16());
            } else if constexpr (bitsize == 32) {
                code.cmpxchg(dword[mem_addr], next.cvt32());
            } else {
                code.cmpxchg(qword[mem_addr], next);
            }
            code.jne(loop, code.T_SHORT);
            const auto resume = code.getCurr();

            ctx.reg_alloc.DefineValue(code, inst, rax);
            ColdEmits(code, ctx).emplace_back([this, emit_cold_stub, vaddr, rhs, load_loc, cmpxchg_loc, resume, fastmem_marker] {
                const auto stub = emit_cold_stub(vaddr, rhs, rax, false, rax, false);
                AddFastmemPatch(load_loc, resume, stub, *fastmem_marker, conf.recompile_on_exclusive_fastmem_failure);
                AddFastmemPatch(cmpxchg_loc, resume, stub, *fastmem_marker, conf.recompile_on_exclusive_fastmem_failure);
            });
        }
    }

    invalidate_flags();
}

void A64EmitX64::EmitA64AtomicAdd8(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicMemoryOp<8, AtomicOp::Add>(ctx, inst);
}
void A64EmitX64::EmitA64AtomicAdd16(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicMemoryOp<16, AtomicOp::Add>(ctx, inst);
}
void A64EmitX64::EmitA64AtomicAdd32(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicMemoryOp<32, AtomicOp::Add>(ctx, inst);
}
void A64EmitX64::EmitA64AtomicAdd64(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicMemoryOp<64, AtomicOp::Add>(ctx, inst);
}
void A64EmitX64::EmitA64AtomicSwap8(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicMemoryOp<8, AtomicOp::Swap>(ctx, inst);
}
void A64EmitX64::EmitA64AtomicSwap16(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicMemoryOp<16, AtomicOp::Swap>(ctx, inst);
}
void A64EmitX64::EmitA64AtomicSwap32(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicMemoryOp<32, AtomicOp::Swap>(ctx, inst);
}
void A64EmitX64::EmitA64AtomicSwap64(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicMemoryOp<64, AtomicOp::Swap>(ctx, inst);
}
void A64EmitX64::EmitA64AtomicClear8(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicMemoryOp<8, AtomicOp::Clear>(ctx, inst);
}
void A64EmitX64::EmitA64AtomicClear16(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicMemoryOp<16, AtomicOp::Clear>(ctx, inst);
}
void A64EmitX64::EmitA64AtomicClear32(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicMemoryOp<32, AtomicOp::Clear>(ctx, inst);
}
void A64EmitX64::EmitA64AtomicClear64(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicMemoryOp<64, AtomicOp::Clear>(ctx, inst);
}
void A64EmitX64::EmitA64AtomicSet8(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicMemoryOp<8, AtomicOp::Set>(ctx, inst);
}
void A64EmitX64::EmitA64AtomicSet16(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicMemoryOp<16, AtomicOp::Set>(ctx, inst);
}
void A64EmitX64::EmitA64AtomicSet32(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicMemoryOp<32, AtomicOp::Set>(ctx, inst);
}
void A64EmitX64::EmitA64AtomicSet64(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicMemoryOp<64, AtomicOp::Set>(ctx, inst);
}
void A64EmitX64::EmitA64AtomicEor8(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicMemoryOp<8, AtomicOp::Eor>(ctx, inst);
}
void A64EmitX64::EmitA64AtomicEor16(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicMemoryOp<16, AtomicOp::Eor>(ctx, inst);
}
void A64EmitX64::EmitA64AtomicEor32(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicMemoryOp<32, AtomicOp::Eor>(ctx, inst);
}
void A64EmitX64::EmitA64AtomicEor64(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicMemoryOp<64, AtomicOp::Eor>(ctx, inst);
}
void A64EmitX64::EmitA64AtomicCompareAndSwap8(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicMemoryOp<8, AtomicOp::CompareAndSwap>(ctx, inst);
}
void A64EmitX64::EmitA64AtomicCompareAndSwap16(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicMemoryOp<16, AtomicOp::CompareAndSwap>(ctx, inst);
}
void A64EmitX64::EmitA64AtomicCompareAndSwap32(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicMemoryOp<32, AtomicOp::CompareAndSwap>(ctx, inst);
}
void A64EmitX64::EmitA64AtomicCompareAndSwap64(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicMemoryOp<64, AtomicOp::CompareAndSwap>(ctx, inst);
}

void A64EmitX64::EmitCoalescedWriteBurst(A64EmitContext& ctx, const CoalescedWriteBurst& burst) {
    ASSERT(!conf.check_halt_on_memory_access && conf.page_table != nullptr && conf.absolute_offset_page_table);
    ASSERT(burst.writes.size() >= 2 && burst.span > 0 && burst.span <= 256);

    const size_t k = burst.writes.size();
    boost::container::small_vector<RegAlloc::ArgumentInfo, 8> w_args;
    w_args.reserve(k);
    for (size_t i = 0; i < k; ++i) {
        w_args.push_back(ctx.reg_alloc.GetArgumentInfo(burst.writes[i].inst));
    }

    const Xbyak::Reg64 anchor = ctx.reg_alloc.UseGpr(code, w_args[0][1]);

    struct StoreVal {
        u8 bitsize;
        s32 rel_from_min;
        int reg_idx;
        bool is_xmm;
        void (*wrapped_fn)() = nullptr;
    };
    boost::container::small_vector<StoreVal, 8> store_vals(k);

    // Lock already-resident XMM values first so spilled 128-bit loads cannot evict them, then
    // load any remaining 128-bit values into XMMs before GPR allocation.
    for (size_t i = 0; i < k; ++i) {
        const auto& w = burst.writes[i];
        const bool in_xmm = w_args[i][2].IsInXmm(ctx.reg_alloc);
        store_vals[i] = StoreVal{
            .bitsize = w.bitsize,
            .rel_from_min = w.offset - burst.d_min,
            .reg_idx = in_xmm ? ctx.reg_alloc.UseXmm(code, w_args[i][2]).getIdx() : -1,
            .is_xmm = in_xmm || (w.bitsize == 128),
        };
    }
    for (size_t i = 0; i < k; ++i) {
        if (store_vals[i].is_xmm && store_vals[i].reg_idx < 0) {
            store_vals[i].reg_idx = ctx.reg_alloc.UseXmm(code, w_args[i][2]).getIdx();
        }
    }

    boost::container::small_vector<std::pair<u64, int>, 8> loaded_imms;
    for (size_t i = 0; i < k; ++i) {
        if (store_vals[i].is_xmm) {
            continue;
        }
        if (w_args[i][2].IsImmediate()) {
            const u64 imm_val = w_args[i][2].GetImmediateU64();
            int reg_idx = -1;
            for (const auto& [v, r] : loaded_imms) {
                if (v == imm_val) {
                    reg_idx = r;
                    break;
                }
            }
            if (reg_idx < 0) {
                reg_idx = ctx.reg_alloc.UseGpr(code, w_args[i][2]).getIdx();
                loaded_imms.emplace_back(imm_val, reg_idx);
            }
            store_vals[i].reg_idx = reg_idx;
        } else {
            store_vals[i].reg_idx = ctx.reg_alloc.UseGpr(code, w_args[i][2]).getIdx();
        }
    }

    // Dedicated scratch GPR for vaddr_min so the cold fallback can walk offsets without
    // aliasing anchor or any stored value GPR.
    const Xbyak::Reg64 vaddr_min = ctx.reg_alloc.ScratchGpr(code);
    for (auto& sv : store_vals) {
        if (sv.is_xmm && (sv.bitsize == 32 || sv.bitsize == 64)) {
            sv.wrapped_fn = GetWriteFallbackXmm(size_t(sv.bitsize), vaddr_min.getIdx(), sv.reg_idx);
        } else {
            sv.wrapped_fn = GetWriteFallback(false, size_t(sv.bitsize), vaddr_min.getIdx(), sv.reg_idx);
        }
        ASSERT(sv.wrapped_fn != nullptr);
    }
    const s32 min_from_anchor = burst.d_min - burst.anchor_offset;
    if (min_from_anchor == 0) {
        code.mov(vaddr_min, anchor);
    } else {
        code.lea(vaddr_min, code.ptr[anchor + FoldedDisp(min_from_anchor)]);
    }

    static const bool burst_recover_env = [] {
        const char* v = std::getenv("EDEN_NX2_BURST_RECOVER");
        return v == nullptr || v[0] != '0';
    }();
    const bool use_recover = burst_recover_env && CanInlineA64PageTableLookup(conf);

    SharedLabel straddle_abort = ctx.GenSharedLabel(), end = ctx.GenSharedLabel();

    // Single page-straddle guard: (vaddr_min & 0xFFF) <= 4096 - span guarantees every byte in
    // [vaddr_min, vaddr_min + span) stays within the single 4 KiB page looked up below.
    {
        const Xbyak::Reg32 page_off = ctx.reg_alloc.ScratchGpr(code).cvt32();
        code.mov(page_off, vaddr_min.cvt32());
        code.and_(page_off, u32(page_table_const_mask));
        code.cmp(page_off, u32(page_table_const_size - burst.span));
        code.ja(*straddle_abort, code.T_NEAR);
        ctx.reg_alloc.Release(page_off);
    }

    auto emit_fast_store = [&](const Xbyak::RegExp& host_base, const StoreVal& sv) {
        const auto dest_ptr = sv.rel_from_min == 0 ? host_base : (host_base + FoldedDisp(sv.rel_from_min));
        if (sv.is_xmm && (sv.bitsize == 32 || sv.bitsize == 64)) {
            if (sv.bitsize == 32) {
                EmitWriteMemoryMovXmm<32>(code, dest_ptr, sv.reg_idx);
            } else {
                EmitWriteMemoryMovXmm<64>(code, dest_ptr, sv.reg_idx);
            }
        } else {
            switch (sv.bitsize) {
            case 32:
                EmitWriteMemoryMov<32>(code, dest_ptr, sv.reg_idx, false);
                break;
            case 64:
                EmitWriteMemoryMov<64>(code, dest_ptr, sv.reg_idx, false);
                break;
            case 128:
                EmitWriteMemoryMov<128>(code, dest_ptr, sv.reg_idx, false);
                break;
            default:
                UNREACHABLE();
            }
        }
    };

    if (use_recover) {
        SharedLabel lookup_abort = ctx.GenSharedLabel();
        SharedLabel fast_rest = ctx.GenSharedLabel();
        SharedLabel cold_rest = ctx.GenSharedLabel();
        const Xbyak::Reg64 page_reg = ctx.reg_alloc.ScratchGpr(code);
        EmitA64PageTableLookupToReg(code, conf, page_reg, vaddr_min, *lookup_abort);
        const auto host_base = page_reg + vaddr_min;
        emit_fast_store(host_base, store_vals[0]);
        code.L(*fast_rest);
        for (size_t i = 1; i < store_vals.size(); ++i) {
            emit_fast_store(host_base, store_vals[i]);
        }

        ColdEmits(code, ctx).emplace_back([this, lookup_abort, straddle_abort, fast_rest, cold_rest,
                                           end, page_reg, vaddr_min, store_vals] {
            auto call_store_fallback = [this](const StoreVal& sv) {
                ASSERT(sv.wrapped_fn != nullptr);
                code.call(sv.wrapped_fn);
            };

            // lookup_abort: guaranteed single 4 KiB page! Execute Store #0 via fallback (which
            // untracks Sticky-RO RasterizerCachedMemory -> PageType::Memory), then re-probe r14
            // inline so Stores 1..k-1 resume directly on the hot fast_rest path.
            code.L(*lookup_abort);
            if (store_vals[0].rel_from_min != 0) {
                code.lea(vaddr_min, code.ptr[vaddr_min + FoldedDisp(store_vals[0].rel_from_min)]);
            }
            call_store_fallback(store_vals[0]);
            if (store_vals[0].rel_from_min != 0) {
                code.lea(vaddr_min, code.ptr[vaddr_min + FoldedDisp(-store_vals[0].rel_from_min)]);
            }
            EmitA64PageTableLookupToReg(code, conf, page_reg, vaddr_min, *cold_rest);
            code.jmp(*fast_rest, code.T_NEAR);

            // straddle_abort: burst spans a 4 KiB page boundary; run Store #0 then fall into cold_rest.
            code.L(*straddle_abort);
            if (store_vals[0].rel_from_min != 0) {
                code.lea(vaddr_min, code.ptr[vaddr_min + FoldedDisp(store_vals[0].rel_from_min)]);
            }
            call_store_fallback(store_vals[0]);
            if (store_vals[0].rel_from_min != 0) {
                code.lea(vaddr_min, code.ptr[vaddr_min + FoldedDisp(-store_vals[0].rel_from_min)]);
            }

            // cold_rest: vaddr_min is at rel 0 on entry; run remaining Stores 1..k-1 via fallbacks.
            code.L(*cold_rest);
            s32 cur_off = 0;
            for (size_t i = 1; i < store_vals.size(); ++i) {
                const auto& sv = store_vals[i];
                const s32 delta = sv.rel_from_min - cur_off;
                if (delta != 0) {
                    code.lea(vaddr_min, code.ptr[vaddr_min + FoldedDisp(delta)]);
                    cur_off = sv.rel_from_min;
                }
                call_store_fallback(sv);
            }
            code.jmp(*end, code.T_NEAR);
        });
    } else {
        // bitsize=8 skips per-access misalignment detection (our page-straddle guard is strictly tighter).
        const auto host_base = EmitVAddrLookup(code, ctx, 8, *straddle_abort, vaddr_min);

        for (const auto& sv : store_vals) {
            emit_fast_store(host_base, sv);
        }

        ColdEmits(code, ctx).emplace_back([this, straddle_abort, end, vaddr_min, store_vals] {
            code.L(*straddle_abort);
            s32 cur_off = 0;
            for (const auto& sv : store_vals) {
                const s32 delta = sv.rel_from_min - cur_off;
                if (delta != 0) {
                    code.lea(vaddr_min, code.ptr[vaddr_min + FoldedDisp(delta)]);
                    cur_off = sv.rel_from_min;
                }
                ASSERT(sv.wrapped_fn != nullptr);
                code.call(sv.wrapped_fn);
            }
            code.jmp(*end, code.T_NEAR);
        });
    }

    code.L(*end);
    code.nzcv_live_pos = nullptr;
    code.nzcv_flags_pos = nullptr;
    code.nzcv_fp_live_pos = nullptr;
    code.nzcv_fp_flags_pos = nullptr;
    code.nzcv_fp_cmp_arg0 = nullptr;
    code.nzcv_fp_cmp_arg1 = nullptr;
    code.nzcv_fp_cmp_arg1_is_zero = false;
    code.nzcv_fp_cmp_fsize = 0;
    code.nzcv_fp_cmp_xmm_a = -1;
    code.nzcv_fp_cmp_xmm_b = -1;
    code.nzcv_fp_clobbered_xmms = 0xFFFFu;
}

void A64EmitX64::EmitCoalescedReadBurst(A64EmitContext& ctx, const CoalescedReadBurst& burst) {
    ASSERT(!conf.check_halt_on_memory_access && conf.page_table != nullptr && conf.absolute_offset_page_table);
    ASSERT(burst.reads.size() >= 2 && burst.span > 0 && burst.span <= 256);

    const size_t k = burst.reads.size();
    boost::container::small_vector<RegAlloc::ArgumentInfo, 8> r_args;
    r_args.reserve(k);
    for (size_t i = 0; i < k; ++i) {
        r_args.push_back(ctx.reg_alloc.GetArgumentInfo(burst.reads[i].inst));
    }

    const Xbyak::Reg64 anchor = ctx.reg_alloc.UseGpr(code, r_args[0][1]);

    struct LoadVal {
        u8 bitsize;
        s32 rel_from_min;
        int dst_idx;
        bool is_xmm;
        void (*wrapped_fn)() = nullptr;
    };
    boost::container::small_vector<LoadVal, 8> load_vals(k);
    for (size_t i = 0; i < k; ++i) {
        const auto& r = burst.reads[i];
        const bool is_xmm = r.use_xmm || (r.bitsize == 128);
        const int dst_idx = is_xmm ? ctx.reg_alloc.ScratchXmm(code).getIdx()
                                   : ctx.reg_alloc.ScratchGpr(code).getIdx();
        load_vals[i] = LoadVal{
            .bitsize = r.bitsize,
            .rel_from_min = r.offset - burst.d_min,
            .dst_idx = dst_idx,
            .is_xmm = is_xmm,
        };
    }

    const Xbyak::Reg64 vaddr_min = ctx.reg_alloc.ScratchGpr(code);
    for (auto& lv : load_vals) {
        if (lv.is_xmm && (lv.bitsize == 32 || lv.bitsize == 64)) {
            lv.wrapped_fn = GetReadFallbackXmm(size_t(lv.bitsize), vaddr_min.getIdx(), lv.dst_idx);
        } else {
            lv.wrapped_fn = GetReadFallback(false, size_t(lv.bitsize), vaddr_min.getIdx(), lv.dst_idx);
        }
        ASSERT(lv.wrapped_fn != nullptr);
    }
    const s32 min_from_anchor = burst.d_min - burst.anchor_offset;
    if (min_from_anchor == 0) {
        code.mov(vaddr_min, anchor);
    } else {
        code.lea(vaddr_min, code.ptr[anchor + FoldedDisp(min_from_anchor)]);
    }

    SharedLabel abort = ctx.GenSharedLabel(), end = ctx.GenSharedLabel();

    // Single page-straddle guard: (vaddr_min & 0xFFF) <= 4096 - span guarantees every byte in
    // [vaddr_min, vaddr_min + span) stays within the single 4 KiB page looked up below.
    {
        const Xbyak::Reg32 page_off = ctx.reg_alloc.ScratchGpr(code).cvt32();
        code.mov(page_off, vaddr_min.cvt32());
        code.and_(page_off, u32(page_table_const_mask));
        code.cmp(page_off, u32(page_table_const_size - burst.span));
        code.ja(*abort, code.T_NEAR);
        ctx.reg_alloc.Release(page_off);
    }

    const auto host_base = EmitVAddrLookup(code, ctx, 8, *abort, vaddr_min);

    for (const auto& lv : load_vals) {
        const auto src_ptr = lv.rel_from_min == 0 ? host_base : (host_base + FoldedDisp(lv.rel_from_min));
        if (lv.is_xmm && (lv.bitsize == 32 || lv.bitsize == 64)) {
            if (lv.bitsize == 32) {
                EmitReadMemoryMovXmm<32>(code, lv.dst_idx, src_ptr);
            } else {
                EmitReadMemoryMovXmm<64>(code, lv.dst_idx, src_ptr);
            }
        } else {
            switch (lv.bitsize) {
            case 32:
                EmitReadMemoryMov<32>(code, lv.dst_idx, src_ptr, false);
                break;
            case 64:
                EmitReadMemoryMov<64>(code, lv.dst_idx, src_ptr, false);
                break;
            case 128:
                EmitReadMemoryMov<128>(code, lv.dst_idx, src_ptr, false);
                break;
            default:
                UNREACHABLE();
            }
        }
    }

    ColdEmits(code, ctx).emplace_back([this, abort, end, vaddr_min, load_vals] {
        code.L(*abort);
        s32 cur_off = 0;
        for (const auto& lv : load_vals) {
            const s32 delta = lv.rel_from_min - cur_off;
            if (delta != 0) {
                code.lea(vaddr_min, code.ptr[vaddr_min + FoldedDisp(delta)]);
                cur_off = lv.rel_from_min;
            }
            ASSERT(lv.wrapped_fn != nullptr);
            code.call(lv.wrapped_fn);
        }
        code.jmp(*end, code.T_NEAR);
    });

    code.L(*end);
    for (size_t i = 0; i < k; ++i) {
        if (load_vals[i].is_xmm) {
            ctx.reg_alloc.DefineValue(code, burst.reads[i].inst, Xbyak::Xmm{load_vals[i].dst_idx});
            if (load_vals[i].bitsize == 32) {
                code.MarkUpper96Zero(burst.reads[i].inst);
            } else if (load_vals[i].bitsize == 64) {
                code.MarkUpper64Zero(burst.reads[i].inst);
            }
        } else {
            ctx.reg_alloc.DefineValue(code, burst.reads[i].inst, Xbyak::Reg64{load_vals[i].dst_idx});
        }
    }
    code.nzcv_live_pos = nullptr;
    code.nzcv_flags_pos = nullptr;
    code.nzcv_fp_live_pos = nullptr;
    code.nzcv_fp_flags_pos = nullptr;
    code.nzcv_fp_cmp_arg0 = nullptr;
    code.nzcv_fp_cmp_arg1 = nullptr;
    code.nzcv_fp_cmp_arg1_is_zero = false;
    code.nzcv_fp_cmp_fsize = 0;
    code.nzcv_fp_cmp_xmm_a = -1;
    code.nzcv_fp_cmp_xmm_b = -1;
    code.nzcv_fp_clobbered_xmms = 0xFFFFu;
}

void A64EmitX64::EmitCheckMemoryAbort(A64EmitContext&, IR::Inst* inst, Xbyak::Label* end) {
    if (!conf.check_halt_on_memory_access) {
        return;
    }

    Xbyak::Label skip;

    const A64::LocationDescriptor current_location{IR::LocationDescriptor{inst->GetArg(0).GetU64()}};

    code.test(dword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, halt_reason))], static_cast<u32>(HaltReason::MemoryAbort));
    if (end) {
        code.jz(*end, code.T_NEAR);
    } else {
        code.jz(skip, code.T_NEAR);
    }
    const u64 abort_pc = current_location.PC();
    if (abort_pc <= 0xFFFF'FFFFULL) {
        code.mov(eax, static_cast<u32>(abort_pc));
    } else {
        code.mov(rax, abort_pc);
    }
    code.mov(qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, pc))], rax);
    code.ForceReturnFromRunCode();
    code.L(skip);
}

}  // namespace Dynarmic::Backend::X64
