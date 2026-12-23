// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "common/x64/xbyak.h"
#include "dynarmic/mcl/bit.hpp"
#include "dynarmic/backend/x64/xbyak.h"
#include "dynarmic/backend/x64/abi.h"
#include "dynarmic/backend/x64/callback.h"
#include "dynarmic/backend/x64/constant_pool.h"
#include "dynarmic/backend/x64/host_feature.h"
#include "dynarmic/backend/x64/jitstate_info.h"
#include "dynarmic/common/cast_util.h"
#include "dynarmic/interface/halt_reason.h"
#include "dynarmic/ir/cond.h"

namespace Dynarmic::Backend::X64 {

using CodePtr = const void*;

struct RunCodeCallbacks {
    ArgCallback LookupBlock;
    ArgCallback AddTicks;
    ArgCallback GetTicksRemaining;
    bool enable_cycle_counting;
    /// Biased offset from ABI_JIT_PTR of a u64 in the JIT state holding the host stack pointer to
    /// restore whenever control is back in the dispatcher (A64 host_call_return); none when rsp never moves.
    std::optional<s32> host_stack_base_offset = std::nullopt;
};

class BlockOfCode final : public Xbyak::CodeGenerator {
public:
    BlockOfCode(RunCodeCallbacks cb, JitStateInfo jsi, size_t total_code_size, std::function<void(BlockOfCode&)> rcp);
    BlockOfCode(const BlockOfCode&) = delete;

    /// Call when external emitters have finished emitting their preludes.
    void PreludeComplete();

    /// Change permissions to RW. This is required to support systems with W^X enforced.
    void EnableWriting();
    /// Change permissions to RX. This is required to support systems with W^X enforced.
    void DisableWriting();

    /// Clears this block of code and resets code pointer to beginning.
    void ClearCache();
    /// Calculates how much space is remaining to use.
    size_t SpaceRemaining() const;
    /// Ensure at least codesize bytes of code cache memory are committed at the current code_ptr.
    void EnsureMemoryCommitted(size_t codesize);

    /// Runs emulated code from code_ptr.
    HaltReason RunCode(void* jit_state, CodePtr code_ptr) const;
    /// Runs emulated code from code_ptr for a single cycle.
    HaltReason StepCode(void* jit_state, CodePtr code_ptr) const;
    /// Code emitter: Returns to dispatcher
    void ReturnFromRunCode(bool mxcsr_already_exited = false);
    /// Code emitter: Returns to dispatcher, forces return to host
    void ForceReturnFromRunCode(bool mxcsr_already_exited = false);
    /// Code emitter: Makes guest MXCSR the current MXCSR
    void SwitchMxcsrOnEntry();
    /// Code emitter: Makes saved host MXCSR the current MXCSR
    void SwitchMxcsrOnExit();
    /// Code emitter: Enter standard ASIMD MXCSR region
    void EnterStandardASIMD();
    /// Code emitter: Leave standard ASIMD MXCSR region
    void LeaveStandardASIMD();
    /// Code emitter: Updates cycles remaining my calling cb.AddTicks and cb.GetTicksRemaining
    /// @note this clobbers ABI caller-save registers
    void UpdateTicks();
    /// Code emitter: Performs a block lookup based on current state
    /// @note this clobbers ABI caller-save registers
    void LookupBlock();

    /// Code emitter: Load required flags for conditional cond from rax into host rflags
    void LoadRequiredFlagsForCondFromRax(IR::Cond cond);

    /// @brief Code emitter: Calls the function
    template<typename F>
        requires std::is_pointer_v<F> && std::is_function_v<std::remove_pointer_t<F>>
    void CallFunction(F fn) {
        ::Common::X64::CallFarFunction(*this, fn);
    }

    /// @brief Code emitter: Calls the lambda. Lambda must not have any captures.
    template<typename Lambda>
    void CallLambda(Lambda l) {
        ::Common::X64::CallFarFunction(*this, Common::FptrCast(l));
    }

    void ZeroExtendFrom(size_t bitsize, Xbyak::Reg64 reg) {
        switch (bitsize) {
        case 8:
            movzx(reg.cvt32(), reg.cvt8());
            return;
        case 16:
            movzx(reg.cvt32(), reg.cvt16());
            return;
        case 32:
            mov(reg.cvt32(), reg.cvt32());
            return;
        case 64:
            return;
        default:
            UNREACHABLE();
        }
    }

    Xbyak::Address Const(const Xbyak::AddressFrame& frame, u64 lower, u64 upper = 0);

    template<size_t esize>
    Xbyak::Address BConst(const Xbyak::AddressFrame& frame, u64 value) {
        return Const(frame, mcl::bit::replicate_element<u64>(esize, value),
                     mcl::bit::replicate_element<u64>(esize, value));
    }

    CodePtr GetCodeBegin() const;
    size_t GetTotalCodeSize() const;

    const void* GetReturnFromRunCodeAddress() const {
        return return_from_run_code[0];
    }

    const void* GetForceReturnFromRunCodeAddress() const {
        return return_from_run_code[FORCE_RETURN];
    }

    void int3() { db(0xCC); }

    /// Allocate memory of `size` bytes from the same block of memory the code is in.
    /// This is useful for objects that need to be placed close to or within code.
    /// The lifetime of this memory is the same as the code around it.
    void* AllocateFromCodeSpace(size_t size);
    /// Mark a page-aligned range inside the code block as non-executable RW data (Windows).
    void ProtectDataOnly(void* base, size_t size);

    void SetCodePtr(CodePtr code_ptr);
    void EnsurePatchLocationSize(CodePtr begin, size_t size);

    static const Xbyak::Reg64 ABI_JIT_PTR;
    // ABI registers
#ifdef _WIN32
    static const Xbyak::Reg64 ABI_RETURN;
    static const Xbyak::Reg64 ABI_PARAM1;
    static const Xbyak::Reg64 ABI_PARAM2;
    static const Xbyak::Reg64 ABI_PARAM3;
    static const Xbyak::Reg64 ABI_PARAM4;
    static const std::array<Xbyak::Reg64, ABI_PARAM_COUNT> ABI_PARAMS;
#else
    static const Xbyak::Reg64 ABI_RETURN;
    static const Xbyak::Reg64 ABI_RETURN2;
    static const Xbyak::Reg64 ABI_PARAM1;
    static const Xbyak::Reg64 ABI_PARAM2;
    static const Xbyak::Reg64 ABI_PARAM3;
    static const Xbyak::Reg64 ABI_PARAM4;
    static const Xbyak::Reg64 ABI_PARAM5;
    static const Xbyak::Reg64 ABI_PARAM6;
    static const std::array<Xbyak::Reg64, ABI_PARAM_COUNT> ABI_PARAMS;
#endif

    JitStateInfo GetJitStateInfo() const { return jsi; }

    bool HasHostFeature(HostFeature feature) const noexcept;

    // Flag reuse (A64 reuse_host_flags). The host flags equal the guest NZCV (x64 layout, CF in
    // ARM polarity unless nzcv_live_cf_inverted is true) while getCurr() == nzcv_live_pos.
    // nzcv_flags_pos/inst: the flags of the Add/Sub/And that defined nzcv_flags_inst (a GetNZCVFromOp)
    // are live while getCurr() == nzcv_flags_pos (CF inverted when nzcv_cf_inverted is true).
    // nzcv_fp_live_pos / nzcv_fp_flags_pos: same for ucomiss/ucomisd (raw x86 ZF/PF/CF live).
    const void* nzcv_live_pos = nullptr;
    const void* nzcv_flags_pos = nullptr;
    const void* nzcv_flags_inst = nullptr;
    bool nzcv_cf_inverted = false;
    bool nzcv_live_cf_inverted = false;
    const void* nzcv_fp_live_pos = nullptr;
    const void* nzcv_fp_flags_pos = nullptr;
    const void* nzcv_fp_flags_inst = nullptr;
    // Operands of the FPCompare32/64 that set nzcv_fp_live_pos (for XMM FCMP+FCSEL).
    const void* nzcv_fp_cmp_arg0 = nullptr;
    const void* nzcv_fp_cmp_arg1 = nullptr;
    bool nzcv_fp_cmp_arg1_is_zero = false;
    u8 nzcv_fp_cmp_fsize = 0;
    // Physical XMM indices of the FPCompare32/64 operands plus bitmask of XMMs written since
    // that compare, so FCSEL can still emit vcmps{s,d} after RegAlloc releases dead args.
    s8 nzcv_fp_cmp_xmm_a = -1;
    s8 nzcv_fp_cmp_xmm_b = -1;
    u16 nzcv_fp_clobbered_xmms = 0;

    // Dead-NZCV elimination (A64 reuse_host_flags), per block: GetNZCVFromOp, FPCompare32/64,
    // and A64SetNZCV instructions whose materialization into [r15 + cpsr_nzcv] can be skipped.
    std::vector<const void*> dead_nzcv_insts;
    // Debug check: an A64SetNZCV store was elided and no real store has followed yet, so
    // [r15 + cpsr_nzcv] is stale and nothing in this block may read it.
    bool nzcv_mem_stale = false;

    // Address folding (A64 fold_address_offsets), per block: Add64(base, disp) instructions whose
    // uses are all eligible fastmem accesses. The Add is not emitted (its value is the base);
    // each access adds disp in its addressing mode.
    std::vector<std::pair<const void*, s32>> folded_address_adds;
    // Scaled-index folding, per block: single-use LogicalShiftLeft{32,64}(idx, 1|2|3) folded into Add{32,64} LEA.
    std::vector<std::pair<const void*, u8>> folded_scaled_shifts;
    // 3-op [base + idx*scale + disp] LEA folding, per block:
    // inner_add = Add64(base, shift_inst, 0) (single-use), outer_add = Add64(inner_add, disp, 0).
    struct FoldedScaledDispAdd {
        const void* outer_add;
        const void* inner_add;
        s32 disp;
    };
    std::vector<FoldedScaledDispAdd> folded_scaled_disp_adds;
    // Single-use FPVectorNeg32/64 / FPNeg32/64 folded into hardware FMA (FMLS/FNMADD/FNMSUB).
    std::vector<const void*> folded_fma_negs;
    // Single-use VectorGetElement32/64 (idx > 0) folded into VectorSetElement32/64 (vinsertps/vshufpd).
    std::vector<const void*> folded_vec_gets;

    // Scalar FP upper-bit zero-extension tracking (per block):
    // upper_zero_flags[inst->GetName()]: 0 = unknown, 1 = bits [127:64] == 0, 2 = bits [127:32] == 0.
    std::vector<u8> upper_zero_flags;
    // A64GetQ instructions whose only uses are lane-0 VectorGetElement32 (32) or VectorGetElement64 (64).
    std::vector<std::pair<const void*, u8>> narrowed_getq;
    // Single-use ZeroExtendLongToQuad([ZeroExtendWordToLong](x)) feeding only A64SetQ.
    struct FoldedSetQZext {
        const void* setq;
        const void* zq;
        const void* zw;  // nullptr for 64-bit ZeroExtendLongToQuad(x)
        u8 width;        // 32 or 64
    };
    std::vector<FoldedSetQZext> folded_setq_zexts;

    void ResetUpperZeroTracking() {
        upper_zero_flags.clear();
        narrowed_getq.clear();
        folded_setq_zexts.clear();
    }
    template<typename InstT>
    void MarkUpper96Zero(const InstT* inst) {
        if (!inst) return;
        const u32 name = inst->GetName();
        if (name == 0) return;
        if (name >= upper_zero_flags.size()) {
            upper_zero_flags.resize(name + 1, 0);
        }
        upper_zero_flags[name] = 2;
    }
    template<typename InstT>
    void MarkUpper64Zero(const InstT* inst) {
        if (!inst) return;
        const u32 name = inst->GetName();
        if (name == 0) return;
        if (name >= upper_zero_flags.size()) {
            upper_zero_flags.resize(name + 1, 0);
        }
        if (upper_zero_flags[name] < 1) {
            upper_zero_flags[name] = 1;
        }
    }
    template<typename InstT>
    bool IsUpper96Zero(const InstT* inst) const {
        if (!inst) return false;
        const u32 name = inst->GetName();
        return name != 0 && name < upper_zero_flags.size() && upper_zero_flags[name] >= 2;
    }
    template<typename InstT>
    bool IsUpper64Zero(const InstT* inst) const {
        if (!inst) return false;
        const u32 name = inst->GetName();
        return name != 0 && name < upper_zero_flags.size() && upper_zero_flags[name] >= 1;
    }
    u8 NarrowedGetQWidth(const void* inst) const {
        for (const auto& [getq, width] : narrowed_getq) {
            if (getq == inst) {
                return width;
            }
        }
        return 0;
    }
    bool IsFoldedSetQZextPart(const void* inst) const {
        for (const auto& entry : folded_setq_zexts) {
            if (entry.zq == inst || entry.zw == inst) {
                return true;
            }
        }
        return false;
    }
    const FoldedSetQZext* FindFoldedSetQZext(const void* setq) const {
        for (const auto& entry : folded_setq_zexts) {
            if (entry.setq == setq) {
                return &entry;
            }
        }
        return nullptr;
    }

    /// A64 elide_redundant_zext.
    bool elide_redundant_zext = false;

    /// Far code (A64 far_code): the last far_size bytes of the code space hold cold code. Call
    /// before PreludeComplete. Does nothing where the code space needs W^X switching.
    void EnableFarCode(size_t far_size);
    bool HasFarCode() const { return far_code_begin != nullptr; }
    bool IsInFarCode() const { return in_far_code; }
    void SwitchToFarCode();
    void SwitchToNearCode();
    bool IsDeadNZCV(const void* inst) const {
        for (const void* dead : dead_nzcv_insts) {
            if (dead == inst) {
                return true;
            }
        }
        return false;
    }
    std::optional<s32> FoldedAddressDisp(const void* inst) const {
        for (const auto& [add, disp] : folded_address_adds) {
            if (add == inst) {
                return disp;
            }
        }
        return std::nullopt;
    }
    std::optional<u8> FoldedScaledShift(const void* inst) const {
        for (const auto& [shift_inst, shift] : folded_scaled_shifts) {
            if (shift_inst == inst) {
                return shift;
            }
        }
        return std::nullopt;
    }
    bool IsFoldedScaledDispInner(const void* inst) const {
        for (const auto& entry : folded_scaled_disp_adds) {
            if (entry.inner_add == inst) {
                return true;
            }
        }
        return false;
    }
    const FoldedScaledDispAdd* FindFoldedScaledDispOuter(const void* inst) const {
        for (const auto& entry : folded_scaled_disp_adds) {
            if (entry.outer_add == inst) {
                return &entry;
            }
        }
        return nullptr;
    }
    bool IsFoldedFmaNeg(const void* inst) const {
        for (const void* neg : folded_fma_negs) {
            if (neg == inst) {
                return true;
            }
        }
        return false;
    }
    bool IsFoldedVecGet(const void* inst) const {
        for (const void* get : folded_vec_gets) {
            if (get == inst) {
                return true;
            }
        }
        return false;
    }

private:
    using RunCodeFuncType = HaltReason (*)(void*, CodePtr);
    static constexpr size_t MXCSR_ALREADY_EXITED = 1 << 0;
    static constexpr size_t FORCE_RETURN = 1 << 1;

    // The commit and far-code state is declared before constant_pool on purpose: the ConstantPool
    // constructor already calls EnsureMemoryCommitted, which reads these, so they have to be
    // initialised first (members are initialised in declaration order).
#ifdef _WIN32
    size_t committed_size = 0;
#endif
    const u8* far_code_begin = nullptr;
    const u8* far_code_ptr = nullptr;
    const u8* near_code_ptr = nullptr;
    bool in_far_code = false;
#ifdef _WIN32
    size_t far_committed_end = 0;
#endif
    ConstantPool constant_pool;
    JitStateInfo jsi;
    std::array<const void*, 4> return_from_run_code;
    RunCodeFuncType run_code = nullptr;
    RunCodeFuncType step_code = nullptr;
    RunCodeCallbacks cb;
    CodePtr code_begin = nullptr;
    bool prelude_complete = false;

    void GenRunCode(std::function<void(BlockOfCode&)> rcp);
};

// RAII guard for flag-neutral emitters: propagates live host integer/FP NZCV flags across the
// emitted instruction sequence whenever `enable` is true and flags were live upon entry.
struct PreserveLiveFlags {
    BlockOfCode& code;
    bool flags_live;
    bool fp_flags_live;
    explicit PreserveLiveFlags(BlockOfCode& c, bool enable = true) noexcept
        : code(c)
        , flags_live(enable && c.nzcv_live_pos != nullptr && c.nzcv_live_pos == c.getCurr())
        , fp_flags_live(enable && c.nzcv_fp_live_pos != nullptr && c.nzcv_fp_live_pos == c.getCurr()) {}
    ~PreserveLiveFlags() noexcept {
        if (flags_live) code.nzcv_live_pos = code.getCurr();
        if (fp_flags_live) code.nzcv_fp_live_pos = code.getCurr();
    }
    PreserveLiveFlags(const PreserveLiveFlags&) = delete;
    PreserveLiveFlags& operator=(const PreserveLiveFlags&) = delete;
};

}  // namespace Dynarmic::Backend::X64
