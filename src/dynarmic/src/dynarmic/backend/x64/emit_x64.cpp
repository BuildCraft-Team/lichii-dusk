// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/x64/emit_x64.h"

#include <iterator>

#include "common/assert.h"
#include <boost/variant/detail/apply_visitor_binary.hpp>
#include "dynarmic/mcl/bit.hpp"
#include "common/common_types.h"
#include "common/container/unordered_map.h"
#include "common/container/unordered_set.h"

#include "dynarmic/backend/x64/block_of_code.h"
#include "dynarmic/backend/x64/nzcv_util.h"
#include "dynarmic/backend/x64/perf_map.h"
#include "dynarmic/backend/x64/stack_layout.h"
#include "dynarmic/backend/x64/verbose_debugging_output.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opcodes.h"

// TODO: Have ARM flags in host flags and not have them use up GPR registers unless necessary.
// TODO: Actually implement that proper instruction selector you've always wanted to sweetheart.

namespace Dynarmic::Backend::X64 {

using namespace Xbyak::util;

EmitContext::EmitContext(RegAlloc& reg_alloc, IR::Block& block, boost::container::stable_vector<Xbyak::Label>& shared_labels)
    : reg_alloc(reg_alloc)
    , block(block)
    , shared_labels(shared_labels)
{}

EmitContext::~EmitContext() = default;

EmitX64::EmitX64(BlockOfCode& code)
        : code(code) {
    exception_handler.Register(code);
}

EmitX64::~EmitX64() = default;

std::optional<EmitX64::BlockDescriptor> EmitX64::GetBasicBlock(IR::LocationDescriptor descriptor) const {
    const auto iter = block_descriptors.find(descriptor);
    if (iter == block_descriptors.end()) {
        return std::nullopt;
    }
    return iter->second;
}

void EmitX64::EmitInvalid(EmitContext&, IR::Inst*) {
    UNREACHABLE();
}

void EmitX64::EmitVoid(EmitContext&, IR::Inst*) {
}

bool IsZeroExtendedU32Producer(const IR::Inst* inst) noexcept {
    switch (inst->GetOpcode()) {
    case IR::Opcode::A64GetW:                     // mov r32, [mem]
    case IR::Opcode::A64ReadMemory8:              // movzx r32, byte[mem]; fallbacks zero-extend
    case IR::Opcode::A64ReadMemory16:             // movzx r32, word[mem]; fallbacks zero-extend
    case IR::Opcode::A64ReadMemory32:             // mov r32, [mem]; fallbacks zero-extend
    case IR::Opcode::A64ExclusiveReadMemory8:     // movzx r32; fallbacks zero-extend
    case IR::Opcode::A64ExclusiveReadMemory16:    // movzx r32; fallbacks zero-extend
    case IR::Opcode::A64ExclusiveReadMemory32:    // mov r32; fallbacks zero-extend
    case IR::Opcode::A64ExclusiveWriteMemory8:    // status is mov r32, 1 / xor r32 + setcc / u32 return
    case IR::Opcode::A64ExclusiveWriteMemory16:
    case IR::Opcode::A64ExclusiveWriteMemory32:
    case IR::Opcode::A64ExclusiveWriteMemory64:
    case IR::Opcode::A64ExclusiveWriteMemory128:
    case IR::Opcode::A64AtomicAdd32:              // lock xadd dword[mem], r32 zero-extends; fallback returns u32->u64
    case IR::Opcode::A64AtomicSwap32:             // xchg dword[mem], r32 zero-extends; fallback returns u32->u64
    case IR::Opcode::A64AtomicClear32:            // mov eax, dword[mem] + lock cmpxchg dword zero-extends
    case IR::Opcode::A64AtomicSet32:              // mov eax, dword[mem] + lock cmpxchg dword zero-extends
    case IR::Opcode::A64AtomicEor32:              // mov eax, dword[mem] + lock cmpxchg dword zero-extends
    case IR::Opcode::LeastSignificantWord:        // mov r32, r32
    case IR::Opcode::Add32:                       // add/adc/lea r32
    case IR::Opcode::Sub32:                       // sub/sbb/add/lea r32
    case IR::Opcode::ConditionalSelect32:         // cmovcc r32 always clears the upper half
    case IR::Opcode::And32:
    case IR::Opcode::AndNot32:
    case IR::Opcode::Or32:
    case IR::Opcode::Eor32:
    case IR::Opcode::Not32:
    case IR::Opcode::Mul32:
    case IR::Opcode::UnsignedDiv32:
    case IR::Opcode::IsZero32:                    // movzx r32, r8
    case IR::Opcode::IsZero64:                    // movzx r64, r8
    case IR::Opcode::LogicalShiftLeftMasked32:
    case IR::Opcode::LogicalShiftRightMasked32:
    case IR::Opcode::ArithmeticShiftRightMasked32:
    case IR::Opcode::RotateRightMasked32:
    case IR::Opcode::ExtractRegister32:
    case IR::Opcode::ReplicateBit32:
    case IR::Opcode::ByteReverseWord:
    case IR::Opcode::CountLeadingZeros32:
    case IR::Opcode::MostSignificantWord:
    case IR::Opcode::ZeroExtendByteToWord:
    case IR::Opcode::ZeroExtendHalfToWord:
    case IR::Opcode::SignExtendByteToWord:
    case IR::Opcode::SignExtendHalfToWord:
    case IR::Opcode::MaxSigned32:
    case IR::Opcode::MaxUnsigned32:
    case IR::Opcode::MinSigned32:
    case IR::Opcode::MinUnsigned32:
    case IR::Opcode::VectorGetElement8:           // pextrb / pextrw+shr+and into r32
    case IR::Opcode::VectorGetElement16:          // pextrw into r32
    case IR::Opcode::FPSingleToFixedS32:
    case IR::Opcode::FPSingleToFixedU32:
    case IR::Opcode::FPDoubleToFixedS32:
    case IR::Opcode::FPDoubleToFixedU32:
    case IR::Opcode::A64GetCFlag:                 // mov r32; shr r32; and r32, 1
    case IR::Opcode::A64GetFPCR:
    case IR::Opcode::A64GetFPSR:                  // GetFPSRImpl returns u32
    case IR::Opcode::A64GetCNTFRQ:
    case IR::Opcode::A64GetCTR:
    case IR::Opcode::A64GetDCZID:
    case IR::Opcode::A64GetNZCVRaw:
        return true;
    case IR::Opcode::LogicalShiftLeft32:
    case IR::Opcode::LogicalShiftRight32:
    case IR::Opcode::ArithmeticShiftRight32:
    case IR::Opcode::BitRotateRight32:
        return !inst->HasAssociatedPseudoOperation();
    default:
        return false;
    }
}

void EmitX64::EmitIdentity(EmitContext& ctx, IR::Inst* inst) {
    PreserveLiveFlags preserve_flags{code};
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (!args[0].IsImmediate()) {
        ctx.reg_alloc.DefineValue(code, inst, args[0]);
        if (code.IsUpper96Zero(args[0].GetInst())) {
            code.MarkUpper96Zero(inst);
        } else if (code.IsUpper64Zero(args[0].GetInst())) {
            code.MarkUpper64Zero(inst);
        }
    }
}

void EmitX64::EmitBreakpoint(EmitContext&, IR::Inst*) {
    code.int3();
}

constexpr bool IsWithin2G(uintptr_t ref, uintptr_t target) {
    const u64 distance = target - (ref + 5);
    return !(distance >= 0x8000'0000ULL && distance <= ~0x8000'0000ULL);
}

void EmitX64::EmitCallHostFunction(EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.reg_alloc.HostCall(code, nullptr, args[1], args[2], args[3]);
    auto target = args[0].GetImmediateU64();
    if (IsWithin2G(uintptr_t(code.getCurr()), target)) {
        auto const f = std::bit_cast<void(*)(void)>(target);
        code.call(f);
    } else {
        code.mov(rax, target);
        code.call(rax);
    }
}

void EmitX64::PushRSBHelper(Xbyak::Reg64 loc_desc_reg, Xbyak::Reg64 index_reg, IR::LocationDescriptor target) {
    using namespace Xbyak::util;

    const auto iter = block_descriptors.find(target);
    CodePtr target_code_ptr = iter != block_descriptors.end()
                                ? iter->second.entrypoint
                                : code.GetReturnFromRunCodeAddress();

    code.mov(index_reg.cvt32(), dword[code.ABI_JIT_PTR + code.GetJitStateInfo().offsetof_rsb_ptr]);
    if (target.Value() <= 0xFFFF'FFFFULL) {
        code.mov(loc_desc_reg.cvt32(), static_cast<u32>(target.Value()));
    } else {
        code.mov(loc_desc_reg, target.Value());
    }
    AddPatchLocation(target, PatchKind::MovRcx);
    EmitPatchMovRcx(target_code_ptr);
    code.mov(qword[code.ABI_JIT_PTR + index_reg * 8 + code.GetJitStateInfo().offsetof_rsb_location_descriptors], loc_desc_reg);
    code.mov(qword[code.ABI_JIT_PTR + index_reg * 8 + code.GetJitStateInfo().offsetof_rsb_codeptrs], rcx);
    // Byte size hack
    DEBUG_ASSERT(code.GetJitStateInfo().rsb_ptr_mask <= 0xFF);
    code.add(index_reg.cvt32(), 1); //flags trashed, 1 single byte, haswell doesn't care
    code.and_(index_reg.cvt32(), u32(code.GetJitStateInfo().rsb_ptr_mask)); //trashes flags
    // Results ready and sort by least needed: give OOO some break
    code.mov(dword[code.ABI_JIT_PTR + code.GetJitStateInfo().offsetof_rsb_ptr], index_reg.cvt32());
}

#ifndef NDEBUG
void EmitX64::EmitVerboseDebuggingOutput(RegAlloc& reg_alloc) {
    code.lea(rsp, ptr[rsp - sizeof(RegisterData)]);
    code.stmxcsr(dword[rsp + offsetof(RegisterData, mxcsr)]);
    for (int i = 0; i < 16; i++) {
        if (rsp.getIdx() == i) {
            continue;
        }
        code.mov(qword[rsp + offsetof(RegisterData, gprs) + sizeof(u64) * i], Xbyak::Reg64{i});
    }
    for (int i = 0; i < 16; i++) {
        code.movaps(xword[rsp + offsetof(RegisterData, xmms) + 2 * sizeof(u64) * i], Xbyak::Xmm{i});
    }
    if (const auto offset = reg_alloc.SpillJitOffset()) {
        code.lea(rax, ptr[code.ABI_JIT_PTR + *offset]);
    } else {
        code.lea(rax, ptr[rsp + sizeof(RegisterData) + ABI_SHADOW_SPACE + offsetof(StackLayout, spill)]);
    }
    code.mov(qword[rsp + offsetof(RegisterData, spill)], rax);

    reg_alloc.EmitVerboseDebuggingOutput(code);

    for (int i = 0; i < 16; i++) {
        if (rsp.getIdx() == i) {
            continue;
        }
        code.mov(Xbyak::Reg64{i}, qword[rsp + offsetof(RegisterData, gprs) + sizeof(u64) * i]);
    }
    for (int i = 0; i < 16; i++) {
        code.movaps(Xbyak::Xmm{i}, xword[rsp + offsetof(RegisterData, xmms) + 2 * sizeof(u64) * i]);
    }
    code.ldmxcsr(dword[rsp + offsetof(RegisterData, mxcsr)]);
    code.add(rsp, sizeof(RegisterData));
}
#endif

void EmitX64::EmitPushRSB(EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(args[0].IsImmediate());
    const u64 unique_hash_of_target = args[0].GetImmediateU64();

    ctx.reg_alloc.ScratchGpr(code, HostLoc::RCX);
    const Xbyak::Reg64 loc_desc_reg = ctx.reg_alloc.ScratchGpr(code);
    const Xbyak::Reg64 index_reg = ctx.reg_alloc.ScratchGpr(code);

    PushRSBHelper(loc_desc_reg, index_reg, IR::LocationDescriptor{unique_hash_of_target});
}

void EmitX64::EmitGetCarryFromOp(EmitContext& ctx, IR::Inst* inst) {
    ctx.reg_alloc.RegisterPseudoOperation(inst);
}

void EmitX64::EmitGetOverflowFromOp(EmitContext& ctx, IR::Inst* inst) {
    ctx.reg_alloc.RegisterPseudoOperation(inst);
}

void EmitX64::EmitGetGEFromOp(EmitContext& ctx, IR::Inst* inst) {
    ctx.reg_alloc.RegisterPseudoOperation(inst);
}

void EmitX64::EmitGetUpperFromOp(EmitContext& ctx, IR::Inst* inst) {
    ctx.reg_alloc.RegisterPseudoOperation(inst);
}

void EmitX64::EmitGetLowerFromOp(EmitContext& ctx, IR::Inst* inst) {
    ctx.reg_alloc.RegisterPseudoOperation(inst);
}

void EmitX64::EmitGetNZFromOp(EmitContext& ctx, IR::Inst* inst) {
    if (ctx.reg_alloc.IsValueLive(inst)) {
        ctx.reg_alloc.RegisterPseudoOperation(inst);
        return;
    }

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    const int bitsize = [&] {
        switch (args[0].GetType()) {
        case IR::Type::U8:
            return 8;
        case IR::Type::U16:
            return 16;
        case IR::Type::U32:
            return 32;
        case IR::Type::U64:
            return 64;
        default:
            UNREACHABLE();
        }
    }();

    const Xbyak::Reg64 nz = ctx.reg_alloc.ScratchGpr(code, HostLoc::RAX);
    const Xbyak::Reg value = ctx.reg_alloc.UseGpr(code, args[0]).changeBit(bitsize);
    code.test(value, value);
    code.lahf();
    code.movzx(eax, ah);
    ctx.reg_alloc.DefineValue(code, inst, nz);
}

void EmitX64::EmitGetNZCVFromOp(EmitContext& ctx, IR::Inst* inst) {
    if (code.IsDeadNZCV(inst)) {
        ctx.reg_alloc.ConsumeDeadPseudoOp(inst);
        return;
    }
    if (ctx.reg_alloc.IsValueLive(inst)) {
        ctx.reg_alloc.RegisterPseudoOperation(inst);
        return;
    }

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    const int bitsize = [&] {
        switch (args[0].GetType()) {
        case IR::Type::U8:
            return 8;
        case IR::Type::U16:
            return 16;
        case IR::Type::U32:
            return 32;
        case IR::Type::U64:
            return 64;
        default:
            UNREACHABLE();
        }
    }();

    const Xbyak::Reg64 nzcv = ctx.reg_alloc.ScratchGpr(code, HostLoc::RAX);
    const Xbyak::Reg value = ctx.reg_alloc.UseGpr(code, args[0]).changeBit(bitsize);
    code.xor_(eax, eax);
    code.test(value, value);
    code.lahf();
    ctx.reg_alloc.DefineValue(code, inst, nzcv);
    code.nzcv_flags_pos = code.getCurr();
    code.nzcv_flags_inst = inst;
}

void EmitX64::EmitGetCFlagFromNZCV(EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    if (args[0].IsImmediate()) {
        const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr(code).cvt32();
        const u32 value = (args[0].GetImmediateU32() >> 8) & 1;
        code.mov(result, value);
        ctx.reg_alloc.DefineValue(code, inst, result);
    } else {
        const Xbyak::Reg32 result = ctx.reg_alloc.UseScratchGpr(code, args[0]).cvt32();
        code.shr(result, 8);
        code.and_(result, 1);
        ctx.reg_alloc.DefineValue(code, inst, result);
    }
}

void EmitX64::EmitNZCVFromPackedFlags(EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    if (args[0].IsImmediate()) {
        const Xbyak::Reg32 nzcv = ctx.reg_alloc.ScratchGpr(code).cvt32();
        u32 value = 0;
        value |= mcl::bit::get_bit<31>(args[0].GetImmediateU32()) ? (1 << 15) : 0;
        value |= mcl::bit::get_bit<30>(args[0].GetImmediateU32()) ? (1 << 14) : 0;
        value |= mcl::bit::get_bit<29>(args[0].GetImmediateU32()) ? (1 << 8) : 0;
        value |= mcl::bit::get_bit<28>(args[0].GetImmediateU32()) ? (1 << 0) : 0;
        code.mov(nzcv, value);
        ctx.reg_alloc.DefineValue(code, inst, nzcv);
    } else if (code.HasHostFeature(HostFeature::FastBMI2)) {
        const Xbyak::Reg32 nzcv = ctx.reg_alloc.UseScratchGpr(code, args[0]).cvt32();
        const Xbyak::Reg32 tmp = ctx.reg_alloc.ScratchGpr(code).cvt32();

        code.shr(nzcv, 28);
        code.mov(tmp, NZCV::x64_mask);
        code.pdep(nzcv, nzcv, tmp);

        ctx.reg_alloc.DefineValue(code, inst, nzcv);
    } else {
        const Xbyak::Reg32 nzcv = ctx.reg_alloc.UseScratchGpr(code, args[0]).cvt32();

        code.shr(nzcv, 28);
        code.imul(nzcv, nzcv, NZCV::to_x64_multiplier);
        code.and_(nzcv, NZCV::x64_mask);
        ctx.reg_alloc.DefineValue(code, inst, nzcv);
    }
}

void EmitX64::EmitAddCycles(size_t cycles) {
    ASSERT(cycles < (std::numeric_limits<s32>::max)());
    code.sub(qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, cycles_remaining)], static_cast<u32>(cycles));
}

Xbyak::Label EmitX64::EmitCond(IR::Cond cond) {
    Xbyak::Label pass;

    if (code.nzcv_fp_live_pos != nullptr && code.nzcv_fp_live_pos == code.getCurr()) {
        // Host flags still hold raw ucomiss/ucomisd ZF/PF/CF (GT:000 LT:001 EQ:100 UN:111).
        code.nzcv_fp_live_pos = nullptr;
        switch (cond) {
        case IR::Cond::EQ: {
            Xbyak::Label fail;
            code.jp(fail);
            code.jz(pass);
            code.L(fail);
            return pass;
        }
        case IR::Cond::NE:
            code.jp(pass);
            code.jnz(pass);
            return pass;
        case IR::Cond::CS:
        case IR::Cond::PL:
            code.jnc(pass);
            code.jp(pass);
            return pass;
        case IR::Cond::CC:
        case IR::Cond::MI: {
            Xbyak::Label fail;
            code.jp(fail);
            code.jc(pass);
            code.L(fail);
            return pass;
        }
        case IR::Cond::VS:
            code.jp(pass);
            return pass;
        case IR::Cond::VC:
            code.jnp(pass);
            return pass;
        case IR::Cond::HI:
            code.ja(pass);
            code.jp(pass);
            return pass;
        case IR::Cond::LS: {
            Xbyak::Label fail;
            code.jp(fail);
            code.jna(pass);
            code.L(fail);
            return pass;
        }
        case IR::Cond::GE:
            code.jae(pass);
            return pass;
        case IR::Cond::LT:
            code.jb(pass);
            return pass;
        case IR::Cond::GT:
            code.ja(pass);
            return pass;
        case IR::Cond::LE:
            code.jbe(pass);
            return pass;
        default:
            UNREACHABLE();
        }
    }

    bool cf_inverted = false;
    if (code.nzcv_live_pos != nullptr && code.nzcv_live_pos == code.getCurr()) {
        // The host flags still hold the guest NZCV (with CF inverted if from dead SUB/CMP without cmc).
        cf_inverted = code.nzcv_live_cf_inverted;
        if (!cf_inverted && (cond == IR::Cond::HI || cond == IR::Cond::LS)) {
            code.cmc();
        }
        code.nzcv_live_pos = nullptr;
        code.nzcv_live_cf_inverted = false;
    } else {
        DEBUG_ASSERT_MSG(!code.nzcv_mem_stale, "dead-NZCV mismatch: condition reads an elided NZCV");
        code.mov(eax, dword[code.ABI_JIT_PTR + code.GetJitStateInfo().offsetof_cpsr_nzcv]);
        code.LoadRequiredFlagsForCondFromRax(cond);
    }

    switch (cond) {
    case IR::Cond::EQ:
        code.jz(pass);
        break;
    case IR::Cond::NE:
        code.jnz(pass);
        break;
    case IR::Cond::CS:
        if (cf_inverted) {
            code.jnc(pass);
        } else {
            code.jc(pass);
        }
        break;
    case IR::Cond::CC:
        if (cf_inverted) {
            code.jc(pass);
        } else {
            code.jnc(pass);
        }
        break;
    case IR::Cond::MI:
        code.js(pass);
        break;
    case IR::Cond::PL:
        code.jns(pass);
        break;
    case IR::Cond::VS:
        code.jo(pass);
        break;
    case IR::Cond::VC:
        code.jno(pass);
        break;
    case IR::Cond::HI:
        code.ja(pass);
        break;
    case IR::Cond::LS:
        code.jna(pass);
        break;
    case IR::Cond::GE:
        code.jge(pass);
        break;
    case IR::Cond::LT:
        code.jl(pass);
        break;
    case IR::Cond::GT:
        code.jg(pass);
        break;
    case IR::Cond::LE:
        code.jle(pass);
        break;
    default:
        UNREACHABLE();
    }
    return pass;
}

EmitX64::BlockDescriptor EmitX64::RegisterBlock(const IR::LocationDescriptor& descriptor, CodePtr entrypoint, size_t size) {
    // Each register takes a process-wide lock and reads the environment: not without a perf map.
    if (PerfMapEnabled()) {
        PerfMapRegister(entrypoint, code.getCurr(), LocationDescriptorToFriendlyName(descriptor));
    }
    Patch(descriptor, entrypoint);

    BlockDescriptor block_desc{entrypoint, size};
    block_descriptors.insert({IR::LocationDescriptor{descriptor.Value()}, block_desc});
    return block_desc;
}

void EmitX64::AddPatchLocation(const IR::LocationDescriptor& target_desc, PatchKind kind) {
    const size_t offset = code.getCurr<const u8*>() - static_cast<const u8*>(code.getCode());
    ASSERT(offset > 0 && offset < (size_t(1) << 30));
    const u32 entry = u32(offset << 2) | u32(kind);
    PatchInformation& patch_info = patch_information[target_desc];
    for (u32& slot : patch_info.first) {
        if (slot == 0) {
            slot = entry;
            return;
        }
    }
    if (!patch_info.rest) {
        patch_info.rest = std::make_unique<std::vector<u32>>();
    }
    patch_info.rest->push_back(entry);
}

void EmitX64::Patch(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr) {
    const auto it = patch_information.find(target_desc);
    if (it == patch_information.end()) {
        return;
    }
    const CodePtr save_code_ptr = code.getCurr();
    const auto patch = [&](u32 entry) {
        code.SetCodePtr(static_cast<const u8*>(code.getCode()) + (entry >> 2));
        switch (PatchKind(entry & 3)) {
        case PatchKind::Jg:
            EmitPatchJg(target_desc, target_code_ptr);
            break;
        case PatchKind::Jz:
            EmitPatchJz(target_desc, target_code_ptr);
            break;
        case PatchKind::Jmp:
            EmitPatchJmp(target_desc, target_code_ptr);
            break;
        case PatchKind::MovRcx:
            EmitPatchMovRcx(target_code_ptr);
            break;
        }
    };
    for (const u32 entry : it->second.first) {
        if (entry != 0) {
            patch(entry);
        }
    }
    if (it->second.rest) {
        for (const u32 entry : *it->second.rest) {
            patch(entry);
        }
    }
    code.SetCodePtr(save_code_ptr);
}

void EmitX64::Unpatch(const IR::LocationDescriptor& target_desc) {
    Patch(target_desc, nullptr);
}

void EmitX64::ClearCache() {
    block_descriptors.clear();
    patch_information.clear();

    PerfMapClear(code.GetCodeBegin(), code.getCode() + code.GetTotalCodeSize());
}

void EmitX64::InvalidateBasicBlocks(const ::Common::unordered_set<IR::LocationDescriptor>& locations) {
    code.EnableWriting();
    for (const auto& descriptor : locations) {
        if (auto const it = block_descriptors.find(descriptor); it != block_descriptors.end()) {
            Unpatch(descriptor);
            block_descriptors.erase(it);
        }
    }
    code.DisableWriting();
}

}  // namespace Dynarmic::Backend::X64
