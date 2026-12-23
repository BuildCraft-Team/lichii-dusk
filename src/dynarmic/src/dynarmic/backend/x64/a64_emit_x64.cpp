// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/x64/a64_emit_x64.h"

#include <algorithm>
#include <cstdlib>
#include <utility>
#include <fmt/format.h>
#include <fmt/ostream.h>
#include "common/assert.h"
#include "common/common_types.h"
#include "dynarmic/ir/terminal.h"
#include "dynarmic/mcl/integer_of_size.hpp"
#include <boost/container/static_vector.hpp>

#include "dynarmic/backend/x64/a64_jitstate.h"
#include "dynarmic/backend/x64/abi.h"
#include "dynarmic/backend/x64/block_of_code.h"
#include "dynarmic/backend/x64/devirtualize.h"
#include "dynarmic/backend/x64/emit_x64.h"
#include "dynarmic/backend/x64/nzcv_util.h"
#include "dynarmic/backend/x64/perf_map.h"
#include "dynarmic/backend/x64/stack_layout.h"
#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/frontend/A64/a64_types.h"
#include "dynarmic/ir/acc_type.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/cond.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opcodes.h"

// TODO: Have ARM flags in host flags and not have them use up GPR registers unless necessary.
// TODO: Actually implement that proper instruction selector you've always wanted to sweetheart.

namespace Dynarmic::Backend::X64 {

using namespace Xbyak::util;

// EDEN_NX2_DEAD_NZCV=0 turns off dead-NZCV elision (skipping unused guest NZCV stores).
static bool DeadNzcvEnabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("EDEN_NX2_DEAD_NZCV");
        return v == nullptr || v[0] != '0';
    }();
    return enabled;
}

static void EmitMovImm64(BlockOfCode& code, Xbyak::Reg64 reg, u64 value) {
    if (value <= 0xFFFF'FFFFULL) {
        code.mov(reg.cvt32(), static_cast<u32>(value));
    } else {
        code.mov(reg, value);
    }
}

A64EmitContext::A64EmitContext(const A64::UserConfig& conf, RegAlloc& reg_alloc, IR::Block& block, boost::container::stable_vector<Xbyak::Label>& shared_labels)
    : EmitContext(reg_alloc, block, shared_labels)
    , conf(conf)
{}

A64::LocationDescriptor A64EmitContext::Location() const {
    return A64::LocationDescriptor{block.Location()};
}

bool A64EmitContext::IsSingleStep() const {
    return Location().SingleStepping();
}

FP::FPCR A64EmitContext::FPCR(bool fpcr_controlled) const {
    return fpcr_controlled ? Location().FPCR() : Location().FPCR().ASIMDStandardValue();
}

A64EmitX64::A64EmitX64(BlockOfCode& code, A64::UserConfig conf, A64::Jit* jit_interface)
        : EmitX64(code), conf(conf), jit_interface{jit_interface} {
    if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        size_t bits = conf.fast_dispatch_table_bits != 0 ? conf.fast_dispatch_table_bits : default_fast_dispatch_table_bits;
        bits = std::clamp<size_t>(bits, 8, 24);
        fast_dispatch_set_size = conf.fast_dispatch_set_associative ? fast_dispatch_ways : 1;
        fast_dispatch_table.resize((size_t(1) << bits) / fast_dispatch_ways);
        fast_dispatch_table_mask = u32(((size_t(1) << bits) - 1) * sizeof(FastDispatchEntry)) & ~u32(fast_dispatch_set_size * sizeof(FastDispatchEntry) - 1);
    }
    code.elide_redundant_zext = conf.elide_redundant_zext;
    if (conf.far_code) {
        code.EnableFarCode(conf.code_cache_size / 4);
    }
    GenMemory128Accessors();
    GenFastmemFallbacks();
    GenCntpctFallback();
    GenTerminalHandlers();
    InitInlineCachePool();
    code.PreludeComplete();
    ClearFastDispatchTable();

    if (conf.fastmem_pointer.has_value()) {
        exception_handler.SetFastmemCallback([this](u64 rip_) {
            return FastmemCallback(rip_);
        });
    }
}

A64EmitX64::~A64EmitX64() = default;

A64EmitX64::BlockDescriptor A64EmitX64::Emit(IR::Block& block) noexcept {
    if (conf.very_verbose_debugging_output) [[unlikely]] {
        std::puts(IR::DumpBlock(block).c_str());
    }

    code.EnableWriting();
    this->reg_alloc.Reset([this] {
        std::bitset<32> gprs = any_gpr;
        if (!conf.omit_block_frame)
            gprs.reset(size_t(HostLoc::RBP));
        if (conf.fastmem_pointer)
            gprs.reset(size_t(HostLoc::R13));
        if (conf.page_table)
            gprs.reset(size_t(HostLoc::R14));
        return gprs;
    }(), any_xmm, conf.spill_to_free_gpr, conf.scratch_copy_to_free_reg,
       HostCallReturn(conf) ? std::optional<s32>{A64JitState::JitOff(offsetof(A64JitState, spill))} : std::nullopt);

    A64EmitContext ctx{conf, reg_alloc, block, shared_labels};

    // Fold Add64(base, disp) into the [r13 + base + disp] address when ALL uses of Add64 are
    // eligible 64-bit fastmem accesses (unchecked 64-bit fastmem wraps identically to guest add).
    code.folded_address_adds.clear();
    code.folded_scaled_shifts.clear();
    code.folded_scaled_disp_adds.clear();
    code.dead_nzcv_insts.clear();
    code.nzcv_mem_stale = false;
    code.ResetUpperZeroTracking();
    if (conf.fold_address_offsets && conf.fastmem_address_space_bits == 64) {
        boost::container::small_vector<std::tuple<IR::Inst*, s32, u32>, 16> add_candidates;
        for (auto& inst : block.instructions) {
            bool is_write = false;
            bool is_cas = false;
            switch (inst.GetOpcode()) {
            case IR::Opcode::A64ReadMemory8:
            case IR::Opcode::A64ReadMemory16:
            case IR::Opcode::A64ReadMemory32:
            case IR::Opcode::A64ReadMemory64:
                break;
            case IR::Opcode::A64WriteMemory8:
            case IR::Opcode::A64WriteMemory16:
            case IR::Opcode::A64WriteMemory32:
            case IR::Opcode::A64WriteMemory64:
            case IR::Opcode::A64AtomicAdd8:
            case IR::Opcode::A64AtomicAdd16:
            case IR::Opcode::A64AtomicAdd32:
            case IR::Opcode::A64AtomicAdd64:
            case IR::Opcode::A64AtomicSwap8:
            case IR::Opcode::A64AtomicSwap16:
            case IR::Opcode::A64AtomicSwap32:
            case IR::Opcode::A64AtomicSwap64:
            case IR::Opcode::A64AtomicClear8:
            case IR::Opcode::A64AtomicClear16:
            case IR::Opcode::A64AtomicClear32:
            case IR::Opcode::A64AtomicClear64:
            case IR::Opcode::A64AtomicSet8:
            case IR::Opcode::A64AtomicSet16:
            case IR::Opcode::A64AtomicSet32:
            case IR::Opcode::A64AtomicSet64:
            case IR::Opcode::A64AtomicEor8:
            case IR::Opcode::A64AtomicEor16:
            case IR::Opcode::A64AtomicEor32:
            case IR::Opcode::A64AtomicEor64:
                is_write = true;
                break;
            case IR::Opcode::A64AtomicCompareAndSwap8:
            case IR::Opcode::A64AtomicCompareAndSwap16:
            case IR::Opcode::A64AtomicCompareAndSwap32:
            case IR::Opcode::A64AtomicCompareAndSwap64:
                is_write = true;
                is_cas = true;
                break;
            case IR::Opcode::A64ReadMemory128: {
                const auto acc = inst.GetArg(2).GetAccType();
                if (acc == IR::AccType::ORDERED || acc == IR::AccType::ORDEREDRW || acc == IR::AccType::LIMITEDORDERED) {
                    continue;
                }
                break;
            }
            case IR::Opcode::A64WriteMemory128: {
                const auto acc = inst.GetArg(3).GetAccType();
                if (acc == IR::AccType::ORDERED || acc == IR::AccType::ORDEREDRW || acc == IR::AccType::LIMITEDORDERED) {
                    continue;
                }
                is_write = true;
                break;
            }
            default:
                continue;
            }
            const IR::Value vaddr = inst.GetArg(1);
            if (vaddr.IsImmediate()) {
                continue;
            }
            IR::Inst* const add = vaddr.GetInst();
            if (add->GetOpcode() != IR::Opcode::Add64 || add->HasAssociatedPseudoOperation()) {
                continue;
            }
            if (is_write && !inst.GetArg(2).IsImmediate() && inst.GetArg(2).GetInst() == add) {
                continue;
            }
            if (is_cas && !inst.GetArg(3).IsImmediate() && inst.GetArg(3).GetInst() == add) {
                continue;
            }
            const IR::Value base = add->GetArg(0);
            const IR::Value offset = add->GetArg(1);
            const IR::Value carry = add->GetArg(2);
            if (base.IsImmediate() || !offset.IsImmediate() || !carry.IsImmediate() || carry.GetU1()) {
                continue;
            }
            const s64 disp = static_cast<s64>(offset.GetImmediateAsU64());
            if (disp < -0x7FFF'FFFF || disp > 0x7FFF'FFFF || !ShouldFastmem(ctx, &inst)) {
                continue;
            }
            if (add->UseCount() == 1) {
                code.folded_address_adds.emplace_back(add, static_cast<s32>(disp));
                continue;
            }
            bool found = false;
            for (auto& [cand, cand_disp, uses] : add_candidates) {
                if (cand == add) {
                    ++uses;
                    found = true;
                    break;
                }
            }
            if (!found) {
                add_candidates.emplace_back(add, static_cast<s32>(disp), u32{1});
            }
        }
        for (const auto& [cand, cand_disp, uses] : add_candidates) {
            if (uses == cand->UseCount()) {
                code.folded_address_adds.emplace_back(cand, cand_disp);
            }
        }
    }

    // Same-page multi-store burst coalescing for software EmitVAddrLookup writes (Sticky-RO /
    // non-fastmem ring-buffer bursts): coalesce consecutive non-ordered 32/64/128-bit software
    // writes sharing a base SSA value within a 256-byte span into one EmitVAddrLookup + one
    // page-straddle guard.
    write_bursts.clear();
    deferred_burst_writes.clear();
    read_bursts.clear();
    deferred_burst_reads.clear();
    if (!conf.check_halt_on_memory_access && conf.page_table != nullptr && conf.absolute_offset_page_table &&
        (conf.detect_misaligned_access_via_page_table == 0 ||
         conf.only_detect_misalignment_via_page_table_on_page_boundary)) {
        struct OpenBurst {
            IR::Inst* base = nullptr;
            s32 d_min = 0;
            s32 d_max_end = 0;
            size_t gap_insts = 0;
            boost::container::small_vector<const IR::Inst*, 6> gpr_vals;
            boost::container::small_vector<u64, 6> imm_vals;
            boost::container::small_vector<CoalescedWriteEntry, 8> writes;
        };
        OpenBurst open;

        auto flush_open_burst = [&] {
            if (open.writes.size() >= 2) {
                boost::container::small_vector<std::pair<IR::Inst*, u32>, 8> add_uses;
                for (const auto& w : open.writes) {
                    if (!w.add_inst || code.FoldedAddressDisp(w.add_inst)) {
                        continue;
                    }
                    bool found = false;
                    for (auto& [a, cnt] : add_uses) {
                        if (a == w.add_inst) {
                            ++cnt;
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        add_uses.emplace_back(w.add_inst, u32{1});
                    }
                }
                auto is_foldable = [&](IR::Inst* add) -> bool {
                    if (!add || code.FoldedAddressDisp(add)) {
                        return false;
                    }
                    for (const auto& w : open.writes) {
                        const IR::Value val = w.inst->GetArg(2);
                        if (!val.IsImmediate() && val.GetInst() == add) {
                            return false;
                        }
                    }
                    for (const auto& [a, cnt] : add_uses) {
                        if (a == add) {
                            return cnt == add->UseCount();
                        }
                    }
                    return false;
                };
                const bool fold_w0 = open.writes[0].add_inst == nullptr || is_foldable(open.writes[0].add_inst);
                if (fold_w0) {
                    for (const auto& w : open.writes) {
                        if (w.add_inst && is_foldable(w.add_inst) && !code.FoldedAddressDisp(w.add_inst)) {
                            code.folded_address_adds.emplace_back(w.add_inst, w.offset);
                        }
                    }
                }
                CoalescedWriteBurst burst;
                burst.end_inst = open.writes.back().inst;
                burst.d_min = open.d_min;
                burst.anchor_offset = fold_w0 ? 0 : open.writes[0].offset;
                burst.span = static_cast<u32>(open.d_max_end - open.d_min);
                burst.writes = open.writes;
                for (size_t i = 0; i + 1 < open.writes.size(); ++i) {
                    deferred_burst_writes.push_back(open.writes[i].inst);
                }
                write_bursts.push_back(std::move(burst));
            }
            open = {};
        };

        auto is_burst_barrier = [](IR::Opcode op) -> bool {
            if (IR::IsMemoryRead(op) || IR::IsMemoryWrite(op) ||
                IR::IsBarrier(op) || IR::AltersExclusiveState(op) ||
                IR::CausesCPUException(op) || IR::IsSetCheckBitOperation(op) ||
                IR::IsCoprocessorInstruction(op) ||
                IR::WritesToCPSR(op) || IR::ReadsFromCPSR(op) ||
                IR::WritesToFPCR(op) || IR::ReadsFromFPCR(op) ||
                IR::WritesToSystemRegister(op)) {
                return true;
            }
            switch (op) {
            case IR::Opcode::PushRSB:
            case IR::Opcode::CallHostFunction:
            case IR::Opcode::A64SetPC:
            case IR::Opcode::A64GetFPSR:
            case IR::Opcode::A64SetFPSR:
            case IR::Opcode::A64GetCNTPCT:
            case IR::Opcode::A64DataCacheOperationRaised:
            case IR::Opcode::A64InstructionCacheOperationRaised:
                return true;
            default:
                return false;
            }
        };

        auto is_ordered_acc = [](IR::AccType acc) -> bool {
            return acc == IR::AccType::ORDERED || acc == IR::AccType::ORDEREDRW ||
                   acc == IR::AccType::LIMITEDORDERED;
        };

        auto try_extract_write = [&](IR::Inst& inst, IR::Inst*& out_base, IR::Inst*& out_add, s32& out_disp, u8& out_bitsize) -> bool {
            switch (inst.GetOpcode()) {
            case IR::Opcode::A64WriteMemory32: out_bitsize = 32; break;
            case IR::Opcode::A64WriteMemory64: out_bitsize = 64; break;
            case IR::Opcode::A64WriteMemory128: out_bitsize = 128; break;
            default: return false;
            }
            if (is_ordered_acc(inst.GetArg(3).GetAccType()) || ShouldFastmem(ctx, &inst)) {
                return false;
            }
            const IR::Value vaddr = inst.GetArg(1);
            if (vaddr.IsImmediate()) {
                return false;
            }
            IR::Inst* const addr_inst = vaddr.GetInst();
            if (code.FoldedAddressDisp(addr_inst)) {
                return false;
            }
            if (addr_inst->GetOpcode() == IR::Opcode::Add64 && !addr_inst->HasAssociatedPseudoOperation()) {
                const IR::Value base = addr_inst->GetArg(0);
                const IR::Value off = addr_inst->GetArg(1);
                const IR::Value carry = addr_inst->GetArg(2);
                if (!base.IsImmediate() && off.IsImmediate() && carry.IsImmediate() && !carry.GetU1()) {
                    const s64 disp = static_cast<s64>(off.GetImmediateAsU64());
                    if (disp >= -0x4000'0000 && disp <= 0x4000'0000 && !code.FoldedAddressDisp(base.GetInst())) {
                        out_base = base.GetInst();
                        out_add = addr_inst;
                        out_disp = static_cast<s32>(disp);
                        return true;
                    }
                }
            }
            out_base = addr_inst;
            out_add = nullptr;
            out_disp = 0;
            return true;
        };

        auto try_add_value_budget = [&](OpenBurst& b, IR::Inst* w_inst, u8 bitsize) -> bool {
            if (bitsize == 128) {
                return true;
            }
            const IR::Value val = w_inst->GetArg(2);
            if (val.IsImmediate()) {
                const u64 imm = val.GetImmediateAsU64();
                for (const u64 existing : b.imm_vals) {
                    if (existing == imm) {
                        return true;
                    }
                }
                if (b.gpr_vals.size() + b.imm_vals.size() >= 6) {
                    return false;
                }
                b.imm_vals.push_back(imm);
                return true;
            }
            const IR::Inst* const val_inst = val.GetInst();
            for (const IR::Inst* existing : b.gpr_vals) {
                if (existing == val_inst) {
                    return true;
                }
            }
            if (b.gpr_vals.size() + b.imm_vals.size() >= 6) {
                return false;
            }
            b.gpr_vals.push_back(val_inst);
            return true;
        };

        for (auto& inst : block.instructions) {
            IR::Inst* cand_base = nullptr;
            IR::Inst* cand_add = nullptr;
            s32 cand_disp = 0;
            u8 cand_bitsize = 0;
            if (try_extract_write(inst, cand_base, cand_add, cand_disp, cand_bitsize)) {
                const s32 cand_end = cand_disp + static_cast<s32>(cand_bitsize / 8);
                bool merged = false;
                if (!open.writes.empty() && open.base == cand_base && open.writes.size() < 8) {
                    const s32 new_min = (std::min)(open.d_min, cand_disp);
                    const s32 new_max_end = (std::max)(open.d_max_end, cand_end);
                    if (static_cast<s64>(new_max_end) - static_cast<s64>(new_min) <= 256 &&
                        try_add_value_budget(open, &inst, cand_bitsize)) {
                        open.d_min = new_min;
                        open.d_max_end = new_max_end;
                        open.gap_insts = 0;
                        open.writes.push_back({&inst, cand_add, cand_disp, cand_bitsize});
                        merged = true;
                    }
                }
                if (!merged) {
                    flush_open_burst();
                    open.base = cand_base;
                    open.d_min = cand_disp;
                    open.d_max_end = cand_end;
                    open.gap_insts = 0;
                    try_add_value_budget(open, &inst, cand_bitsize);
                    open.writes.push_back({&inst, cand_add, cand_disp, cand_bitsize});
                }
                continue;
            }
            if (!open.writes.empty()) {
                if (is_burst_barrier(inst.GetOpcode()) || ++open.gap_insts > 16) {
                    flush_open_burst();
                }
            }
        }
        flush_open_burst();

        // Symmetric same-page multi-load burst coalescing for software EmitVAddrLookup reads
        // (LDP / LD1 / consecutive non-fastmem struct loads): coalesce consecutive non-ordered
        // 32/64/128-bit software reads sharing a base within 256 bytes into one EmitVAddrLookup
        // + one page-straddle guard, flushing before any consumer of an open read or barrier.
        struct OpenReadBurst {
            IR::Inst* base = nullptr;
            s32 d_min = 0;
            s32 d_max_end = 0;
            size_t gap_insts = 0;
            size_t gpr_dests = 0;
            boost::container::small_vector<CoalescedReadEntry, 8> reads;
        };
        OpenReadBurst open_reads;

        auto flush_open_read_burst = [&] {
            if (open_reads.reads.size() >= 2) {
                boost::container::small_vector<std::pair<IR::Inst*, u32>, 8> add_uses;
                for (const auto& r : open_reads.reads) {
                    if (!r.add_inst || code.FoldedAddressDisp(r.add_inst)) {
                        continue;
                    }
                    bool found = false;
                    for (auto& [a, cnt] : add_uses) {
                        if (a == r.add_inst) {
                            ++cnt;
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        add_uses.emplace_back(r.add_inst, u32{1});
                    }
                }
                auto is_read_add_foldable = [&](IR::Inst* add) -> bool {
                    if (!add || code.FoldedAddressDisp(add)) {
                        return false;
                    }
                    for (const auto& [a, cnt] : add_uses) {
                        if (a == add) {
                            return cnt == add->UseCount();
                        }
                    }
                    return false;
                };
                const bool fold_r0 = open_reads.reads[0].add_inst == nullptr ||
                                     is_read_add_foldable(open_reads.reads[0].add_inst);
                if (fold_r0) {
                    for (const auto& r : open_reads.reads) {
                        if (r.add_inst && is_read_add_foldable(r.add_inst) &&
                            !code.FoldedAddressDisp(r.add_inst)) {
                            code.folded_address_adds.emplace_back(r.add_inst, r.offset);
                        }
                    }
                }
                CoalescedReadBurst burst;
                burst.end_inst = open_reads.reads.back().inst;
                burst.d_min = open_reads.d_min;
                burst.anchor_offset = fold_r0 ? 0 : open_reads.reads[0].offset;
                burst.span = static_cast<u32>(open_reads.d_max_end - open_reads.d_min);
                burst.reads = open_reads.reads;
                for (size_t i = 0; i + 1 < open_reads.reads.size(); ++i) {
                    deferred_burst_reads.push_back(open_reads.reads[i].inst);
                }
                read_bursts.push_back(std::move(burst));
            }
            open_reads = {};
        };

        auto inst_uses_open_read = [&](const IR::Inst& inst) -> bool {
            if (open_reads.reads.empty()) {
                return false;
            }
            for (size_t a = 0; a < inst.NumArgs(); ++a) {
                const IR::Value arg = inst.GetArg(a);
                if (!arg.IsImmediate()) {
                    const IR::Inst* const dep = arg.GetInst();
                    for (const auto& r : open_reads.reads) {
                        if (r.inst == dep) {
                            return true;
                        }
                    }
                }
            }
            return false;
        };

        auto try_extract_read = [&](IR::Inst& inst, IR::Inst*& out_base, IR::Inst*& out_add,
                                    s32& out_disp, u8& out_bitsize, bool& out_use_xmm) -> bool {
            switch (inst.GetOpcode()) {
            case IR::Opcode::A64ReadMemory32: out_bitsize = 32; break;
            case IR::Opcode::A64ReadMemory64: out_bitsize = 64; break;
            case IR::Opcode::A64ReadMemory128: out_bitsize = 128; break;
            default: return false;
            }
            if (!inst.HasUses() || inst.HasAssociatedPseudoOperation()) {
                return false;
            }
            const IR::AccType acc = inst.GetArg(2).GetAccType();
            if (is_ordered_acc(acc) || ShouldFastmem(ctx, &inst)) {
                return false;
            }
            out_use_xmm = (out_bitsize == 128) || (acc == IR::AccType::VEC);
            const IR::Value vaddr = inst.GetArg(1);
            if (vaddr.IsImmediate()) {
                return false;
            }
            IR::Inst* const addr_inst = vaddr.GetInst();
            if (code.FoldedAddressDisp(addr_inst)) {
                return false;
            }
            if (addr_inst->GetOpcode() == IR::Opcode::Add64 && !addr_inst->HasAssociatedPseudoOperation()) {
                const IR::Value base = addr_inst->GetArg(0);
                const IR::Value off = addr_inst->GetArg(1);
                const IR::Value carry = addr_inst->GetArg(2);
                if (!base.IsImmediate() && off.IsImmediate() && carry.IsImmediate() && !carry.GetU1()) {
                    const s64 disp = static_cast<s64>(off.GetImmediateAsU64());
                    if (disp >= -0x4000'0000 && disp <= 0x4000'0000 && !code.FoldedAddressDisp(base.GetInst())) {
                        out_base = base.GetInst();
                        out_add = addr_inst;
                        out_disp = static_cast<s32>(disp);
                        return true;
                    }
                }
            }
            out_base = addr_inst;
            out_add = nullptr;
            out_disp = 0;
            return true;
        };

        for (auto& inst : block.instructions) {
            if (inst_uses_open_read(inst)) {
                flush_open_read_burst();
            }
            IR::Inst* cand_base = nullptr;
            IR::Inst* cand_add = nullptr;
            s32 cand_disp = 0;
            u8 cand_bitsize = 0;
            bool cand_use_xmm = false;
            if (try_extract_read(inst, cand_base, cand_add, cand_disp, cand_bitsize, cand_use_xmm)) {
                const s32 cand_end = cand_disp + static_cast<s32>(cand_bitsize / 8);
                bool merged = false;
                const size_t next_gpr_dests = open_reads.gpr_dests + (cand_use_xmm ? 0 : 1);
                if (!open_reads.reads.empty() && open_reads.base == cand_base &&
                    open_reads.reads.size() < 8 && next_gpr_dests <= 6) {
                    const s32 new_min = (std::min)(open_reads.d_min, cand_disp);
                    const s32 new_max_end = (std::max)(open_reads.d_max_end, cand_end);
                    if (static_cast<s64>(new_max_end) - static_cast<s64>(new_min) <= 256) {
                        open_reads.d_min = new_min;
                        open_reads.d_max_end = new_max_end;
                        open_reads.gap_insts = 0;
                        open_reads.gpr_dests = next_gpr_dests;
                        open_reads.reads.push_back({&inst, cand_add, cand_disp, cand_bitsize, cand_use_xmm});
                        merged = true;
                    }
                }
                if (!merged) {
                    flush_open_read_burst();
                    open_reads.base = cand_base;
                    open_reads.d_min = cand_disp;
                    open_reads.d_max_end = cand_end;
                    open_reads.gap_insts = 0;
                    open_reads.gpr_dests = cand_use_xmm ? 0 : 1;
                    open_reads.reads.push_back({&inst, cand_add, cand_disp, cand_bitsize, cand_use_xmm});
                }
                continue;
            }
            if (!open_reads.reads.empty()) {
                if (is_burst_barrier(inst.GetOpcode()) || ++open_reads.gap_insts > 16) {
                    flush_open_read_burst();
                }
            }
        }
        flush_open_read_burst();
    }

    // Fold single-use LogicalShiftLeft{32,64}(idx, 1|2|3) into Add{32,64} scaled-index LEA [base + idx * scale].
    for (auto& inst : block.instructions) {
        const auto add_op = inst.GetOpcode();
        if ((add_op != IR::Opcode::Add64 && add_op != IR::Opcode::Add32) ||
            inst.HasAssociatedPseudoOperation() || code.FoldedAddressDisp(&inst)) {
            continue;
        }
        const IR::Value carry = inst.GetArg(2);
        if (!carry.IsImmediate() || carry.GetU1()) {
            continue;
        }
        const IR::Value a0 = inst.GetArg(0);
        const IR::Value a1 = inst.GetArg(1);
        if (a0.IsImmediate() || a1.IsImmediate()) {
            continue;
        }
        const IR::Opcode expected_shift = add_op == IR::Opcode::Add64
            ? IR::Opcode::LogicalShiftLeft64
            : IR::Opcode::LogicalShiftLeft32;
        auto try_fold_shift = [&](IR::Inst* maybe_shift) -> bool {
            if (maybe_shift->GetOpcode() != expected_shift ||
                maybe_shift->UseCount() != 1 || maybe_shift->HasAssociatedPseudoOperation()) {
                return false;
            }
            const IR::Value src = maybe_shift->GetArg(0);
            const IR::Value sh = maybe_shift->GetArg(1);
            if (src.IsImmediate() || !sh.IsImmediate()) {
                return false;
            }
            const u8 amt = sh.GetU8();
            if (amt < 1 || amt > 3) {
                return false;
            }
            code.folded_scaled_shifts.emplace_back(maybe_shift, amt);
            return true;
        };
        if (!try_fold_shift(a1.GetInst())) {
            try_fold_shift(a0.GetInst());
        }
    }

    // Fold Add64(Add64(base, LSL(idx, 1|2|3), 0), disp, 0) into 3-op LEA [base + idx*scale + disp].
    if (!code.folded_scaled_shifts.empty()) {
        for (auto& inst : block.instructions) {
            if (inst.GetOpcode() != IR::Opcode::Add64 || inst.HasAssociatedPseudoOperation() ||
                code.FoldedAddressDisp(&inst)) {
                continue;
            }
            const IR::Value carry = inst.GetArg(2);
            if (!carry.IsImmediate() || carry.GetU1()) {
                continue;
            }
            const IR::Value a0 = inst.GetArg(0);
            const IR::Value a1 = inst.GetArg(1);
            if (a0.IsImmediate() || !a1.IsImmediate()) {
                continue;
            }
            const s64 disp = static_cast<s64>(a1.GetU64());
            if (!std::in_range<s32>(disp)) {
                continue;
            }
            IR::Inst* const inner = a0.GetInst();
            if (inner->GetOpcode() != IR::Opcode::Add64 || inner->UseCount() != 1 ||
                inner->HasAssociatedPseudoOperation() || code.FoldedAddressDisp(inner) ||
                code.IsFoldedScaledDispInner(inner) || code.FindFoldedScaledDispOuter(inner) != nullptr) {
                continue;
            }
            const IR::Value ic = inner->GetArg(2);
            if (!ic.IsImmediate() || ic.GetU1()) {
                continue;
            }
            const IR::Value ia0 = inner->GetArg(0);
            const IR::Value ia1 = inner->GetArg(1);
            if (ia0.IsImmediate() || ia1.IsImmediate()) {
                continue;
            }
            if (!code.FoldedScaledShift(ia1.GetInst()) && !code.FoldedScaledShift(ia0.GetInst())) {
                continue;
            }
            code.folded_scaled_disp_adds.push_back({&inst, inner, static_cast<s32>(disp)});
        }
    }

    // Fold single-use FPVectorNeg/FPNeg into hardware FMA, single-use VectorGetElement32/64 into
    // VectorSetElement32/64 (vinsertps/vshufpd), narrow scalar-only A64GetQ to vmovd/vmovq,
    // fold single-use ZeroExtend* -> A64SetQ chains, and fold IsZero/TestBit into CheckBit.
    code.folded_fma_negs.clear();
    code.folded_vec_gets.clear();
    bool has_push_rsb = false;
    boost::container::small_vector<std::tuple<IR::Inst*, u8, u32>, 16> getq_cands;
    for (auto& inst : block.instructions) {
        const auto op = inst.GetOpcode();
        if (op == IR::Opcode::PushRSB) {
            has_push_rsb = true;
        } else if (op == IR::Opcode::A64GetQ && inst.UseCount() > 0) {
            getq_cands.emplace_back(&inst, u8{0}, u32{0});
        } else if (op == IR::Opcode::A64SetQ && !inst.GetArg(1).IsImmediate()) {
            IR::Inst* const zq = inst.GetArg(1).GetInst();
            if (zq->GetOpcode() == IR::Opcode::ZeroExtendLongToQuad &&
                zq->UseCount() == 1 && !zq->HasAssociatedPseudoOperation() &&
                !zq->GetArg(0).IsImmediate()) {
                IR::Inst* const inner = zq->GetArg(0).GetInst();
                if (inner->GetOpcode() == IR::Opcode::ZeroExtendWordToLong &&
                    inner->UseCount() == 1 && !inner->HasAssociatedPseudoOperation() &&
                    !inner->GetArg(0).IsImmediate()) {
                    code.folded_setq_zexts.push_back({&inst, zq, inner, 32});
                } else {
                    code.folded_setq_zexts.push_back({&inst, zq, nullptr, 64});
                }
            }
        }
        if (code.HasHostFeature(HostFeature::FMA)) {
            if (op == IR::Opcode::FPVectorMulAdd32 || op == IR::Opcode::FPVectorMulAdd64) {
                const bool fpcr_controlled = inst.GetArg(3).GetU1();
                const bool needs_rounding = ctx.FPCR(fpcr_controlled).FZ() &&
                                            !ctx.HasOptimization(OptimizationFlag::Unsafe_ReducedErrorFP);
                const bool needs_nan = !(ctx.FPCR(fpcr_controlled).DN() ||
                                         ctx.HasOptimization(OptimizationFlag::Unsafe_InaccurateNaN));
                if (!needs_rounding && !needs_nan) {
                    const IR::Opcode neg_op = op == IR::Opcode::FPVectorMulAdd32 ? IR::Opcode::FPVectorNeg32
                                                                                 : IR::Opcode::FPVectorNeg64;
                    for (size_t i = 0; i <= 2; ++i) {
                        const IR::Value arg = inst.GetArg(i);
                        if (!arg.IsImmediate()) {
                            IR::Inst* const neg = arg.GetInst();
                            if (neg->GetOpcode() == neg_op && neg->UseCount() == 1 && !neg->GetArg(0).IsImmediate()) {
                                code.folded_fma_negs.push_back(neg);
                            }
                        }
                    }
                }
            } else if (op == IR::Opcode::FPMulAdd32 || op == IR::Opcode::FPMulAdd64 ||
                       op == IR::Opcode::FPMulSub32 || op == IR::Opcode::FPMulSub64) {
                const bool needs_rounding = ctx.FPCR().FZ() &&
                                            !ctx.HasOptimization(OptimizationFlag::Unsafe_ReducedErrorFP);
                const bool needs_nan = !(ctx.FPCR().DN() ||
                                         ctx.HasOptimization(OptimizationFlag::Unsafe_InaccurateNaN));
                if (!needs_rounding && !needs_nan) {
                    const bool is_32 = op == IR::Opcode::FPMulAdd32 || op == IR::Opcode::FPMulSub32;
                    const IR::Opcode neg_op = is_32 ? IR::Opcode::FPNeg32 : IR::Opcode::FPNeg64;
                    for (size_t i = 0; i <= 2; ++i) {
                        const IR::Value arg = inst.GetArg(i);
                        if (!arg.IsImmediate()) {
                            IR::Inst* const neg = arg.GetInst();
                            if (neg->GetOpcode() == neg_op && neg->UseCount() == 1 && !neg->GetArg(0).IsImmediate()) {
                                code.folded_fma_negs.push_back(neg);
                            }
                        }
                    }
                }
            }
        }
        if (code.HasHostFeature(HostFeature::AVX) &&
            (op == IR::Opcode::VectorSetElement32 || op == IR::Opcode::VectorSetElement64)) {
            const IR::Value elem = inst.GetArg(2);
            if (!elem.IsImmediate()) {
                IR::Inst* const get = elem.GetInst();
                const IR::Opcode get_op = op == IR::Opcode::VectorSetElement32 ? IR::Opcode::VectorGetElement32
                                                                                : IR::Opcode::VectorGetElement64;
                if (get->GetOpcode() == get_op && get->UseCount() == 1 &&
                    !get->GetArg(0).IsImmediate() && get->GetArg(1).IsImmediate() &&
                    get->GetArg(1).GetU8() > 0) {
                    code.folded_vec_gets.push_back(get);
                }
            }
        }
    }
    if (!getq_cands.empty()) {
        for (auto& inst : block.instructions) {
            const auto op = inst.GetOpcode();
            const size_t nargs = inst.NumArgs();
            for (size_t i = 0; i < nargs; ++i) {
                const IR::Value arg = inst.GetArg(i);
                if (arg.IsImmediate()) {
                    continue;
                }
                IR::Inst* const def = arg.GetInst();
                if (def->GetOpcode() != IR::Opcode::A64GetQ) {
                    continue;
                }
                for (auto& [cand, width, seen] : getq_cands) {
                    if (cand != def) {
                        continue;
                    }
                    u8 need_width = 0xFF;
                    if (i == 0 && (op == IR::Opcode::VectorGetElement32 || op == IR::Opcode::VectorGetElement64) &&
                        inst.GetArg(1).IsImmediate() && inst.GetArg(1).GetU8() == 0) {
                        need_width = op == IR::Opcode::VectorGetElement32 ? 32 : 64;
                    }
                    if (need_width != 0xFF && (width == 0 || width == need_width)) {
                        width = need_width;
                        ++seen;
                    } else {
                        width = 0xFF;
                    }
                    break;
                }
            }
        }
        for (const auto& [cand, width, seen] : getq_cands) {
            if ((width == 32 || width == 64) && seen == cand->UseCount()) {
                code.narrowed_getq.emplace_back(cand, width);
            }
        }
    }

    folded_check_bit_src = nullptr;
    if (conf.reuse_host_flags && !conf.enable_cycle_counting && !has_push_rsb &&
        !block.instructions.empty() && std::holds_alternative<IR::Term::CheckBit>(block.GetTerminal())) {
        IR::Inst& last = block.instructions.back();
        if (last.GetOpcode() == IR::Opcode::A64SetCheckBit && !last.GetArg(0).IsImmediate()) {
            IR::Inst* const src = last.GetArg(0).GetInst();
            const auto src_op = src->GetOpcode();
            if ((src_op == IR::Opcode::IsZero32 || src_op == IR::Opcode::IsZero64 ||
                 (src_op == IR::Opcode::TestBit && src->GetArg(1).IsImmediate() && src->GetArg(1).GetU8() < 64)) &&
                src->UseCount() == 1 && !src->HasAssociatedPseudoOperation() && !src->GetArg(0).IsImmediate()) {
                folded_check_bit_src = src;
            }
        }
    }

    // Dead-NZCV elimination (Layer 2A intra-block + Layer 2B same-page lookahead):
    // Skip materializing NZCV into RAX + [r15 + cpsr_nzcv] when every consumer reads live host flags
    // directly and NZCV is overwritten before exit (or proved overwritten on both direct Term::If targets).
    if (conf.reuse_host_flags && !conf.enable_cycle_counting && !ctx.IsSingleStep() &&
        !conf.check_halt_on_memory_access && DeadNzcvEnabled()) {
        const auto fits_s32 = [](IR::Value v) -> bool {
            return v.IsImmediate() && std::in_range<s32>(static_cast<s64>(v.GetImmediateAsU64()));
        };
        const auto invert_cond = [](IR::Cond c) -> IR::Cond {
            switch (c) {
            case IR::Cond::EQ: return IR::Cond::NE;
            case IR::Cond::NE: return IR::Cond::EQ;
            case IR::Cond::CS: return IR::Cond::CC;
            case IR::Cond::CC: return IR::Cond::CS;
            case IR::Cond::MI: return IR::Cond::PL;
            case IR::Cond::PL: return IR::Cond::MI;
            case IR::Cond::VS: return IR::Cond::VC;
            case IR::Cond::VC: return IR::Cond::VS;
            case IR::Cond::HI: return IR::Cond::LS;
            case IR::Cond::LS: return IR::Cond::HI;
            case IR::Cond::GE: return IR::Cond::LT;
            case IR::Cond::LT: return IR::Cond::GE;
            case IR::Cond::GT: return IR::Cond::LE;
            case IR::Cond::LE: return IR::Cond::GT;
            default: return c;
            }
        };
        const auto is_non_ordered_acc = [](IR::AccType acc) -> bool {
            return acc != IR::AccType::ORDERED && acc != IR::AccType::ORDEREDRW &&
                   acc != IR::AccType::LIMITEDORDERED;
        };
        const auto is_flag_preserving_and_propagating = [&](const IR::Inst& cur) -> bool {
            const auto cop = cur.GetOpcode();
            switch (cop) {
            case IR::Opcode::Identity:
            case IR::Opcode::Void:
            case IR::Opcode::ZeroVector:
            case IR::Opcode::A64GetW:
            case IR::Opcode::A64GetX:
            case IR::Opcode::A64GetS:
            case IR::Opcode::A64GetD:
            case IR::Opcode::A64GetQ:
            case IR::Opcode::A64GetSP:
                return true;
            case IR::Opcode::A64GetTPIDR:
            case IR::Opcode::A64GetTPIDRRO:
                return conf.inline_tpidr_in_jit_state;
            case IR::Opcode::A64SetW:
            case IR::Opcode::A64SetX:
                return !cur.GetArg(1).IsImmediate() || fits_s32(cur.GetArg(1));
            case IR::Opcode::A64SetSP:
                return !cur.GetArg(0).IsImmediate() || fits_s32(cur.GetArg(0));
            case IR::Opcode::A64SetS:
            case IR::Opcode::A64SetD:
            case IR::Opcode::A64SetQ:
                return !cur.GetArg(1).IsImmediate();
            case IR::Opcode::A64ReadMemory8:
            case IR::Opcode::A64ReadMemory16:
            case IR::Opcode::A64ReadMemory32:
            case IR::Opcode::A64ReadMemory64:
            case IR::Opcode::A64ReadMemory128:
                return conf.fastmem_address_space_bits == 64 &&
                       is_non_ordered_acc(cur.GetArg(2).GetAccType()) &&
                       !cur.GetArg(1).IsImmediate() &&
                       ShouldFastmem(ctx, const_cast<IR::Inst*>(&cur)).has_value();
            case IR::Opcode::A64WriteMemory8:
            case IR::Opcode::A64WriteMemory16:
            case IR::Opcode::A64WriteMemory32:
                return conf.fastmem_address_space_bits == 64 &&
                       is_non_ordered_acc(cur.GetArg(3).GetAccType()) &&
                       !cur.GetArg(1).IsImmediate() &&
                       ShouldFastmem(ctx, const_cast<IR::Inst*>(&cur)).has_value();
            case IR::Opcode::A64WriteMemory64:
                return conf.fastmem_address_space_bits == 64 &&
                       is_non_ordered_acc(cur.GetArg(3).GetAccType()) &&
                       !cur.GetArg(1).IsImmediate() &&
                       (!cur.GetArg(2).IsImmediate() || fits_s32(cur.GetArg(2))) &&
                       ShouldFastmem(ctx, const_cast<IR::Inst*>(&cur)).has_value();
            case IR::Opcode::A64WriteMemory128:
                return conf.fastmem_address_space_bits == 64 &&
                       is_non_ordered_acc(cur.GetArg(3).GetAccType()) &&
                       !cur.GetArg(1).IsImmediate() && !cur.GetArg(2).IsImmediate() &&
                       ShouldFastmem(ctx, const_cast<IR::Inst*>(&cur)).has_value();
            case IR::Opcode::SignExtendByteToWord:
            case IR::Opcode::SignExtendHalfToWord:
            case IR::Opcode::SignExtendByteToLong:
            case IR::Opcode::SignExtendHalfToLong:
            case IR::Opcode::SignExtendWordToLong:
            case IR::Opcode::ZeroExtendByteToWord:
            case IR::Opcode::ZeroExtendHalfToWord:
            case IR::Opcode::ZeroExtendByteToLong:
            case IR::Opcode::ZeroExtendHalfToLong:
            case IR::Opcode::ZeroExtendWordToLong:
            case IR::Opcode::ZeroExtendLongToQuad:
            case IR::Opcode::LeastSignificantByte:
            case IR::Opcode::LeastSignificantHalf:
            case IR::Opcode::LeastSignificantWord:
            case IR::Opcode::FPAbs32:
            case IR::Opcode::FPAbs64:
            case IR::Opcode::FPNeg32:
            case IR::Opcode::FPNeg64:
            case IR::Opcode::FPVectorAbs32:
            case IR::Opcode::FPVectorAbs64:
            case IR::Opcode::FPVectorNeg32:
            case IR::Opcode::FPVectorNeg64:
            case IR::Opcode::VectorZeroUpper:
            case IR::Opcode::VectorZeroExtend64:
            case IR::Opcode::VectorBroadcast32:
            case IR::Opcode::VectorBroadcast64:
                return !cur.GetArg(0).IsImmediate();
            case IR::Opcode::VectorGetElement32:
            case IR::Opcode::VectorGetElement64:
                return !cur.GetArg(0).IsImmediate() && cur.GetArg(1).IsImmediate() &&
                       (cur.GetArg(1).GetU8() == 0 || code.IsFoldedVecGet(&cur));
            case IR::Opcode::VectorBroadcastElement32:
            case IR::Opcode::VectorBroadcastElement64:
                return !cur.GetArg(0).IsImmediate() && cur.GetArg(1).IsImmediate();
            case IR::Opcode::LogicalShiftLeft32:
            case IR::Opcode::LogicalShiftLeft64:
                return code.FoldedScaledShift(&cur).has_value();
            case IR::Opcode::RotateRightMasked32:
            case IR::Opcode::RotateRightMasked64:
                return code.HasHostFeature(HostFeature::BMI2) &&
                       !cur.GetArg(0).IsImmediate() && cur.GetArg(1).IsImmediate();
            case IR::Opcode::VectorAdd8:
            case IR::Opcode::VectorAdd16:
            case IR::Opcode::VectorAdd32:
            case IR::Opcode::VectorAdd64:
            case IR::Opcode::VectorSub8:
            case IR::Opcode::VectorSub16:
            case IR::Opcode::VectorSub32:
            case IR::Opcode::VectorSub64:
            case IR::Opcode::VectorAnd:
            case IR::Opcode::VectorAndNot:
            case IR::Opcode::VectorOr:
            case IR::Opcode::VectorEor:
                return !cur.GetArg(0).IsImmediate() && !cur.GetArg(1).IsImmediate();
            case IR::Opcode::FPAdd32:
            case IR::Opcode::FPAdd64:
            case IR::Opcode::FPSub32:
            case IR::Opcode::FPSub64:
            case IR::Opcode::FPMul32:
            case IR::Opcode::FPMul64:
            case IR::Opcode::FPDiv32:
            case IR::Opcode::FPDiv64:
                return code.HasHostFeature(HostFeature::AVX) &&
                       (ctx.FPCR().DN() || ctx.HasOptimization(OptimizationFlag::Unsafe_InaccurateNaN)) &&
                       !cur.GetArg(0).IsImmediate() && !cur.GetArg(1).IsImmediate();
            case IR::Opcode::FPMulAdd32:
            case IR::Opcode::FPMulAdd64:
            case IR::Opcode::FPMulSub32:
            case IR::Opcode::FPMulSub64:
                return code.HasHostFeature(HostFeature::FMA | HostFeature::AVX) &&
                       !(ctx.FPCR().FZ() && !ctx.HasOptimization(OptimizationFlag::Unsafe_ReducedErrorFP)) &&
                       (ctx.FPCR().DN() || ctx.HasOptimization(OptimizationFlag::Unsafe_InaccurateNaN)) &&
                       !cur.GetArg(0).IsImmediate() && !cur.GetArg(1).IsImmediate() && !cur.GetArg(2).IsImmediate();
            case IR::Opcode::FPVectorAdd32:
            case IR::Opcode::FPVectorAdd64:
            case IR::Opcode::FPVectorSub32:
            case IR::Opcode::FPVectorSub64:
            case IR::Opcode::FPVectorMul32:
            case IR::Opcode::FPVectorMul64:
            case IR::Opcode::FPVectorDiv32:
            case IR::Opcode::FPVectorDiv64:
                return code.HasHostFeature(HostFeature::AVX) &&
                       (ctx.FPCR(cur.GetArg(2).GetU1()).DN() || ctx.HasOptimization(OptimizationFlag::Unsafe_InaccurateNaN)) &&
                       !cur.GetArg(0).IsImmediate() && !cur.GetArg(1).IsImmediate();
            case IR::Opcode::FPVectorMulAdd32:
            case IR::Opcode::FPVectorMulAdd64:
                return code.HasHostFeature(HostFeature::FMA | HostFeature::AVX) &&
                       !(ctx.FPCR(cur.GetArg(3).GetU1()).FZ() && !ctx.HasOptimization(OptimizationFlag::Unsafe_ReducedErrorFP)) &&
                       (ctx.FPCR(cur.GetArg(3).GetU1()).DN() || ctx.HasOptimization(OptimizationFlag::Unsafe_InaccurateNaN)) &&
                       !cur.GetArg(0).IsImmediate() && !cur.GetArg(1).IsImmediate() && !cur.GetArg(2).IsImmediate();
            case IR::Opcode::Add32:
            case IR::Opcode::Add64:
                return !cur.HasAssociatedPseudoOperation() &&
                       cur.GetArg(2).IsImmediate() && !cur.GetArg(2).GetU1() &&
                       !cur.GetArg(0).IsImmediate() &&
                       (!cur.GetArg(1).IsImmediate() || fits_s32(cur.GetArg(1)));
            case IR::Opcode::Sub32:
            case IR::Opcode::Sub64:
                return !cur.HasAssociatedPseudoOperation() &&
                       cur.GetArg(2).IsImmediate() && cur.GetArg(2).GetU1() &&
                       !cur.GetArg(0).IsImmediate() && fits_s32(cur.GetArg(1)) &&
                       static_cast<u64>(static_cast<s64>(cur.GetArg(1).GetImmediateAsU64())) != 0xFFFF'FFFF'8000'0000ULL;
            default:
                return false;
            }
        };
        const auto is_non_callback_side_effect = [](IR::Opcode cop) -> bool {
            switch (cop) {
            case IR::Opcode::A64SetW:
            case IR::Opcode::A64SetX:
            case IR::Opcode::A64SetS:
            case IR::Opcode::A64SetD:
            case IR::Opcode::A64SetQ:
            case IR::Opcode::A64SetSP:
            case IR::Opcode::A64SetTPIDR:
            case IR::Opcode::A64SetPC:
            case IR::Opcode::A64SetCheckBit:
            case IR::Opcode::A64ClearExclusive:
            case IR::Opcode::A64DataSynchronizationBarrier:
            case IR::Opcode::A64DataMemoryBarrier:
            case IR::Opcode::A64ReadMemory8:
            case IR::Opcode::A64ReadMemory16:
            case IR::Opcode::A64ReadMemory32:
            case IR::Opcode::A64ReadMemory64:
            case IR::Opcode::A64ReadMemory128:
            case IR::Opcode::A64WriteMemory8:
            case IR::Opcode::A64WriteMemory16:
            case IR::Opcode::A64WriteMemory32:
            case IR::Opcode::A64WriteMemory64:
            case IR::Opcode::A64WriteMemory128:
                return true;
            default:
                return false;
            }
        };

        for (auto set_it = block.instructions.begin(); set_it != block.instructions.end(); ++set_it) {
            if (set_it->GetOpcode() != IR::Opcode::A64SetNZCV || set_it->GetArg(0).IsImmediate()) {
                continue;
            }
            IR::Inst* const val_inst = set_it->GetArg(0).GetInst();
            if (val_inst->UseCount() != 1) {
                continue;
            }
            const auto val_op = val_inst->GetOpcode();
            bool is_fp = false;
            bool cf_inverted = false;
            bool producer_adjacent = false;

            if (val_op == IR::Opcode::GetNZCVFromOp) {
                if (val_inst->GetArg(0).IsImmediate()) {
                    continue;
                }
                IR::Inst* const op_inst = val_inst->GetArg(0).GetInst();
                const auto op_code = op_inst->GetOpcode();
                switch (op_code) {
                case IR::Opcode::Add32:
                case IR::Opcode::Add64:
                case IR::Opcode::And32:
                case IR::Opcode::And64:
                case IR::Opcode::AndNot32:
                case IR::Opcode::AndNot64:
                    cf_inverted = false;
                    break;
                case IR::Opcode::Sub32:
                case IR::Opcode::Sub64:
                    cf_inverted = op_inst->GetArg(2).IsImmediate() && op_inst->GetArg(2).GetU1();
                    break;
                default:
                    continue;
                }
                // Verify only zero-emitting pseudo-ops of op_inst lie between op_inst and set_it.
                producer_adjacent = false;
                for (auto back_it = set_it; back_it != block.instructions.begin();) {
                    --back_it;
                    if (&*back_it == op_inst) {
                        producer_adjacent = true;
                        break;
                    }
                    const auto bop = back_it->GetOpcode();
                    if ((bop == IR::Opcode::GetNZCVFromOp || bop == IR::Opcode::GetCarryFromOp ||
                         bop == IR::Opcode::GetOverflowFromOp) &&
                        !back_it->GetArg(0).IsImmediate() && back_it->GetArg(0).GetInst() == op_inst) {
                        continue;
                    }
                    break;
                }
            } else if (val_op == IR::Opcode::FPCompare32 || val_op == IR::Opcode::FPCompare64) {
                is_fp = true;
                producer_adjacent = (set_it != block.instructions.begin() && &*std::prev(set_it) == val_inst);
            } else {
                continue;
            }

            bool flags_intact = producer_adjacent;
            bool overwritten = false;
            bool unsafe = false;

            for (auto cur = std::next(set_it); cur != block.instructions.end(); ++cur) {
                const auto cop = cur->GetOpcode();
                if (cop == IR::Opcode::A64SetNZCV || cop == IR::Opcode::A64SetNZCVRaw) {
                    overwritten = true;
                    break;
                }
                if (cop == IR::Opcode::ConditionalSelect32 || cop == IR::Opcode::ConditionalSelect64 ||
                    cop == IR::Opcode::ConditionalSelectNZCV) {
                    if (!flags_intact) {
                        unsafe = true;
                        break;
                    }
                    const IR::Cond cond = cur->GetArg(0).GetCond();
                    const bool a1_imm = cur->GetArg(1).IsImmediate();
                    const bool a2_imm = cur->GetArg(2).IsImmediate();
                    if (cond == IR::Cond::AL || cond == IR::Cond::NV) {
                        if (a1_imm || a2_imm) {
                            unsafe = true;
                            break;
                        }
                        continue;
                    }
                    if (!is_fp) {
                        if (!a1_imm && !a2_imm) {
                            if (!cf_inverted && (cond == IR::Cond::HI || cond == IR::Cond::LS)) {
                                flags_intact = false;
                            }
                        } else if (a1_imm != a2_imm) {
                            const IR::Cond eff = a2_imm ? cond : invert_cond(cond);
                            if (!cf_inverted && (eff == IR::Cond::HI || eff == IR::Cond::LS)) {
                                flags_intact = false;
                            }
                        } else {
                            const u64 mask = cop == IR::Opcode::ConditionalSelect64 ? ~u64{0} : 0xFFFF'FFFFULL;
                            const u64 t = cur->GetArg(1).GetImmediateAsU64() & mask;
                            const u64 e = cur->GetArg(2).GetImmediateAsU64() & mask;
                            const bool is_cset = (t == 1 && e == 0) || (t == 0 && e == 1);
                            const bool is_csetm = (t == mask && e == 0) || (t == 0 && e == mask);
                            if (!is_cset && !is_csetm) {
                                unsafe = true;
                                break;
                            }
                            const IR::Cond eff = (t == 0) ? invert_cond(cond) : cond;
                            if (is_csetm || (!cf_inverted && (eff == IR::Cond::HI || eff == IR::Cond::LS))) {
                                flags_intact = false;
                            }
                        }
                    } else {
                        if (!a1_imm && !a2_imm) {
                            // Fast path 3 handles all 14 FP conditions and preserves nzcv_fp_live_pos.
                        } else if (a1_imm && a2_imm) {
                            const u64 mask = cop == IR::Opcode::ConditionalSelect64 ? ~u64{0} : 0xFFFF'FFFFULL;
                            const u64 t = cur->GetArg(1).GetImmediateAsU64() & mask;
                            const u64 e = cur->GetArg(2).GetImmediateAsU64() & mask;
                            const bool is_cset = (t == 1 && e == 0) || (t == 0 && e == 1);
                            const bool is_csetm = (t == mask && e == 0) || (t == 0 && e == mask);
                            if (!is_cset && !is_csetm) {
                                unsafe = true;
                                break;
                            }
                            const IR::Cond eff = (t == 0) ? invert_cond(cond) : cond;
                            if (eff != IR::Cond::VS && eff != IR::Cond::VC &&
                                eff != IR::Cond::GE && eff != IR::Cond::LT &&
                                eff != IR::Cond::GT && eff != IR::Cond::LE) {
                                unsafe = true;
                                break;
                            }
                            if (is_csetm) {
                                flags_intact = false;
                            }
                        } else {
                            // Fast path 2 (single-imm CSEL) does not consume live FP flags.
                            unsafe = true;
                            break;
                        }
                    }
                    continue;
                }
                if (IR::ReadsFromCPSR(cop) || cop == IR::Opcode::A64CallSupervisor ||
                    cop == IR::Opcode::A64ExceptionRaised || cop == IR::Opcode::PushRSB) {
                    unsafe = true;
                    break;
                }
                if (IR::MayHaveSideEffects(cop) && !is_non_callback_side_effect(cop)) {
                    unsafe = true;
                    break;
                }
                if (flags_intact && !is_flag_preserving_and_propagating(*cur)) {
                    flags_intact = false;
                }
            }

            if (unsafe) {
                continue;
            }
            if (!overwritten) {
                if (!block.dead_nzcv_at_exit || has_push_rsb) {
                    continue;
                }
                if (const auto* term_if = std::get_if<IR::Term::If>(&block.terminal)) {
                    if (term_if->if_ != IR::Cond::AL && term_if->if_ != IR::Cond::NV && !flags_intact) {
                        continue;
                    }
                } else if (std::holds_alternative<IR::Term::CheckBit>(block.terminal)) {
                    // CheckBit does not consume NZCV at exit.
                } else if (const auto* term_leaf = std::get_if<IR::Term::LeafTerminal>(&block.terminal)) {
                    if (!std::holds_alternative<IR::Term::LinkBlock>(*term_leaf) &&
                        !std::holds_alternative<IR::Term::LinkBlockFast>(*term_leaf)) {
                        continue;
                    }
                } else {
                    continue;
                }
            }
            code.dead_nzcv_insts.push_back(val_inst);
            code.dead_nzcv_insts.push_back(&*set_it);
        }
    }

    // Start emitting.
    code.align();
    const auto* const entrypoint = code.getCurr();
    code.nzcv_flags_pos = nullptr;
    code.nzcv_live_pos = nullptr;
    code.nzcv_cf_inverted = false;
    code.nzcv_live_cf_inverted = false;
    code.nzcv_fp_flags_pos = nullptr;
    code.nzcv_fp_live_pos = nullptr;
    code.nzcv_fp_cmp_arg0 = nullptr;
    code.nzcv_fp_cmp_arg1 = nullptr;
    code.nzcv_fp_cmp_arg1_is_zero = false;
    code.nzcv_fp_cmp_fsize = 0;
    code.nzcv_fp_cmp_xmm_a = -1;
    code.nzcv_fp_cmp_xmm_b = -1;
    code.nzcv_fp_clobbered_xmms = 0;
    pc_in_rax_pos = nullptr;
    check_bit_fail_cc = CheckBitFailCC::None;
    svc_0x1e_cntpct_pending = false;
    block_has_set_fpcr = false;
    call_return_target.reset();
    emitting_block = true;
    pending_exit_stubs.clear();
    pending_ic_misses.clear();
    if (!conf.omit_block_frame) {
        code.mov(code.qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, abi_base_pointer)], rbp);
        code.lea(rbp, code.ptr[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, abi_base_pointer) - 8]);
    }

    DEBUG_ASSERT(block.GetCondition() == IR::Cond::AL);
    typedef void (EmitX64::*EmitHandlerFn)(EmitContext& context, IR::Inst* inst);
    constexpr EmitHandlerFn opcode_handlers[] = {
#define OPCODE(name, type, ...) &EmitX64::Emit##name,
#define A32OPC(name, type, ...)
#define A64OPC(name, type, ...)
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC
    };
    typedef void (A64EmitX64::*A64EmitHandlerFn)(A64EmitContext& context, IR::Inst* inst);
    constexpr A64EmitHandlerFn a64_handlers[] = {
#define OPCODE(...)
#define A32OPC(...)
#define A64OPC(name, type, ...) &A64EmitX64::EmitA64##name,
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC
    };

    for (auto& inst : block.instructions) {
        if (&inst == folded_check_bit_src) {
            continue;
        }
        if (!code.folded_scaled_disp_adds.empty() && code.IsFoldedScaledDispInner(&inst)) {
            continue;
        }
        if (!code.folded_setq_zexts.empty() && code.IsFoldedSetQZextPart(&inst)) {
            continue;
        }
        if (!deferred_burst_writes.empty() &&
            std::find(deferred_burst_writes.begin(), deferred_burst_writes.end(), &inst) != deferred_burst_writes.end()) {
            continue;
        }
        if (!deferred_burst_reads.empty() &&
            std::find(deferred_burst_reads.begin(), deferred_burst_reads.end(), &inst) != deferred_burst_reads.end()) {
            continue;
        }
        auto const opcode = inst.GetOpcode();
        if (opcode == IR::Opcode::A64SetFPCR) {
            block_has_set_fpcr = true;
        }
        if (svc_0x1e_cntpct_pending && opcode != IR::Opcode::A64GetCNTPCT) {
            svc_0x1e_cntpct_pending = false;
        }
        if (!write_bursts.empty()) {
            bool emitted_burst = false;
            for (const auto& burst : write_bursts) {
                if (burst.end_inst == &inst) {
                    EmitCoalescedWriteBurst(ctx, burst);
                    emitted_burst = true;
                    break;
                }
            }
            if (emitted_burst) {
                goto finish_this_inst;
            }
        }
        if (!read_bursts.empty()) {
            bool emitted_burst = false;
            for (const auto& burst : read_bursts) {
                if (burst.end_inst == &inst) {
                    EmitCoalescedReadBurst(ctx, burst);
                    emitted_burst = true;
                    break;
                }
            }
            if (emitted_burst) {
                goto finish_this_inst;
            }
        }
        // Call the relevant Emit* member function.
        switch (opcode) {
#define OPCODE(name, type, ...) case IR::Opcode::name: goto opcode_branch;
#define A32OPC(name, type, ...)
#define A64OPC(name, type, ...) case IR::Opcode::A64##name: goto a64_branch;
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC
        default:
            UNREACHABLE();
        }
opcode_branch:
        // PushRSB has an A64 version (the opcode table holds EmitX64's).
        if (opcode == IR::Opcode::PushRSB) {
            EmitPushRSB(ctx, &inst);
        } else {
            (this->*opcode_handlers[size_t(opcode)])(ctx, &inst);
        }
        goto finish_this_inst;
a64_branch:
        (this->*a64_handlers[size_t(opcode) - std::size(opcode_handlers)])(ctx, &inst);
finish_this_inst:
        ctx.reg_alloc.EndOfAllocScope();
#ifndef NDEBUG
        if (conf.very_verbose_debugging_output)
            EmitVerboseDebuggingOutput(reg_alloc);
#endif
    }

    reg_alloc.AssertNoMoreUses();
    if (conf.enable_cycle_counting) {
        EmitAddCycles(block.CycleCount());
        code.nzcv_live_pos = nullptr;
        code.nzcv_fp_live_pos = nullptr;
    }
    if (!conf.omit_block_frame) {
        // mov leaves the flags alone.
        const bool flags_live = code.nzcv_live_pos == code.getCurr();
        const bool fp_flags_live = code.nzcv_fp_live_pos == code.getCurr();
        code.mov(rbp, code.qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, abi_base_pointer)]);
        if (flags_live)
            code.nzcv_live_pos = code.getCurr();
        if (fp_flags_live)
            code.nzcv_fp_live_pos = code.getCurr();
    }
    if (call_return_target && !ctx.IsSingleStep()) {
        const bool keep_pc_in_rax = pc_in_rax_pos != nullptr && pc_in_rax_pos == code.getCurr();
        EmitHostCall(*call_return_target);
        if (keep_pc_in_rax) {
            pc_in_rax_pos = code.getCurr();
        }
    }
    call_return_target.reset();
    EmitTerminal(block.terminal, ctx.Location().SetSingleStepping(false), ctx.IsSingleStep());
    code.folded_address_adds.clear();
    code.folded_scaled_shifts.clear();
    code.folded_scaled_disp_adds.clear();
    code.folded_fma_negs.clear();
    code.folded_vec_gets.clear();
    code.dead_nzcv_insts.clear();
    code.nzcv_mem_stale = false;
    code.ResetUpperZeroTracking();
    write_bursts.clear();
    deferred_burst_writes.clear();
    read_bursts.clear();
    deferred_burst_reads.clear();
    code.nzcv_flags_pos = nullptr;
    code.nzcv_live_pos = nullptr;
    code.nzcv_cf_inverted = false;
    code.nzcv_live_cf_inverted = false;
    code.nzcv_fp_flags_pos = nullptr;
    code.nzcv_fp_live_pos = nullptr;
    code.nzcv_fp_cmp_arg0 = nullptr;
    code.nzcv_fp_cmp_arg1 = nullptr;
    code.nzcv_fp_cmp_arg1_is_zero = false;
    code.nzcv_fp_cmp_fsize = 0;
    code.nzcv_fp_cmp_xmm_a = -1;
    code.nzcv_fp_cmp_xmm_b = -1;
    code.nzcv_fp_clobbered_xmms = 0;
    pc_in_rax_pos = nullptr;
    check_bit_fail_cc = CheckBitFailCC::None;
    folded_check_bit_src = nullptr;
    svc_0x1e_cntpct_pending = false;
    block_has_set_fpcr = false;
    code.int3();
    const bool far_code = code.HasFarCode();
    if (far_code) {
        code.SwitchToFarCode();
    }
    FlushPendingExitStubs();
    emitting_block = false;
    for (auto& deferred_emit : ctx.far_deferred_emits)
        deferred_emit();
    for (auto& deferred_emit : ctx.deferred_emits)
        deferred_emit();
    if (far_code) {
        code.SwitchToNearCode();
    } else {
        code.int3();
    }

    const size_t size = size_t(code.getCurr() - entrypoint);

    const A64::LocationDescriptor descriptor{block.Location()};
    const A64::LocationDescriptor end_location{block.EndLocation()};

    const auto range = boost::icl::discrete_interval<u64>::closed(descriptor.PC(), end_location.PC() - 1);
    block_ranges.AddRange(range, descriptor);

    auto bdesc = RegisterBlock(descriptor, entrypoint, size);
    code.DisableWriting();
    shared_labels.clear();
    return bdesc;
}

void A64EmitX64::ClearCache() {
    EmitX64::ClearCache();
    exit_stubs.clear();
    pending_exit_stubs.clear();
    pending_ic_misses.clear();
    block_ranges.ClearCache();
    ClearFastDispatchTable();
    ClearInlineCachePool();
    fastmem_patch_info.clear();
    if (code.HasFarCode()) {
        read_fallbacks.clear();
        write_fallbacks.clear();
        read_fallbacks_xmm.clear();
        write_fallbacks_xmm.clear();
        exclusive_write_fallbacks.clear();
    }
}

void A64EmitX64::InvalidateCacheRanges(const boost::icl::interval_set<u64>& ranges) {
    InvalidateBasicBlocks(block_ranges.InvalidateRanges(ranges));
}

void A64EmitX64::ClearFastDispatchTable() {
    if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        std::fill(fast_dispatch_table.begin(), fast_dispatch_table.end(), FastDispatchCacheLine{});
    }
}

CodePtr A64EmitX64::LookupFastDispatch(u64 location_descriptor) const {
    if (!fast_dispatch_table_lookup) {
        return nullptr;
    }
    const FastDispatchEntry* const set = &(*fast_dispatch_table_lookup)(location_descriptor);
    for (size_t way = 0; way < fast_dispatch_set_size; ++way) {
        if (set[way].location_descriptor == location_descriptor) {
            return set[way].code_ptr;
        }
    }
    return nullptr;
}

void A64EmitX64::InsertFastDispatch(u64 location_descriptor, CodePtr code_ptr) {
    if (!fast_dispatch_table_lookup) {
        return;
    }
    FastDispatchEntry* const set = &(*fast_dispatch_table_lookup)(location_descriptor);
    for (size_t way = fast_dispatch_set_size - 1; way > 0; --way) {
        set[way] = set[way - 1];
    }
    set[0] = {location_descriptor, code_ptr};
}

void A64EmitX64::InitInlineCachePool() {
#ifndef DYNARMIC_ENABLE_NO_EXECUTE_SUPPORT
    if (!conf.HasOptimization(OptimizationFlag::FastDispatch) || conf.enable_cycle_counting ||
        terminal_handler_fast_dispatch_hint_rax == nullptr || terminal_handler_fast_dispatch_ic_miss == nullptr) {
        return;
    }
    const size_t total_size = code.GetTotalCodeSize();
    const size_t desired_capacity = total_size >= 64 * 1024 * 1024 ? size_t{65536} : size_t{2048};
    const size_t ic_bytes = desired_capacity * sizeof(InlineCacheEntry);
    // Keep plenty of headroom in the near region for small unit-test caches.
    if (code.getSize() + 4096 + ic_bytes + 256 * 1024 >= total_size / 2) {
        return;
    }
    code.EnsureMemoryCommitted(4096 + ic_bytes + 4096);
    const size_t cur_addr = reinterpret_cast<uintptr_t>(code.getCurr());
    const size_t pad = (4096 - (cur_addr & 4095)) & 4095;
    if (pad != 0) {
        code.AllocateFromCodeSpace(pad);
    }
    ic_pool = static_cast<InlineCacheEntry*>(code.AllocateFromCodeSpace(ic_bytes));
    // Mark the dedicated 4 KiB-aligned IC pages as non-executable RW data so writes to IC slots
    // never share a page with executable code (zero SMC machine clears on Golden Cove / Alder Lake).
    code.ProtectDataOnly(ic_pool, ic_bytes);
    ic_pool_capacity = desired_capacity;
    ic_pool_used = 0;
    const void* const fallback = terminal_handler_fast_dispatch_hint_rax;
    for (size_t i = 0; i < ic_pool_capacity; ++i) {
        ic_pool[i] = {0xFFFF'FFFF'FFFF'FFFFull, fallback};
    }
#endif
}

void A64EmitX64::ClearInlineCachePool() {
    if (!ic_pool) {
        return;
    }
    const void* const fallback = terminal_handler_fast_dispatch_hint_rax;
    for (size_t i = 0; i < ic_pool_used; ++i) {
        ic_pool[i] = {0xFFFF'FFFF'FFFF'FFFFull, fallback};
    }
    ic_pool_used = 0;
}

A64EmitX64::InlineCacheEntry* A64EmitX64::AllocInlineCacheSlot() {
    if (!ic_pool || ic_pool_used >= ic_pool_capacity) {
        return nullptr;
    }
    InlineCacheEntry* const slot = &ic_pool[ic_pool_used++];
    slot->pc = 0xFFFF'FFFF'FFFF'FFFFull;
    slot->code_ptr = terminal_handler_fast_dispatch_hint_rax;
    return slot;
}

Xbyak::Label* A64EmitX64::AddPendingIcMiss(InlineCacheEntry* slot) {
    Xbyak::Label* const label = &shared_labels.emplace_back();
    pending_ic_misses.push_back(PendingIcMiss{label, slot});
    return label;
}

void A64EmitX64::GenTerminalHandlers() {
    // location_descriptor ends up in rbx
    //static_assert(ABI_ALL_CALLEE_SAVE.test(size_t(HostLoc::R12)));
    const auto calculate_location_descriptor = [this] {
        // This calculation has to match up with A64::LocationDescriptor::UniqueHash
        code.mov(rbx, qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, pc))]);
        code.and_(rbx, qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, pc_mask))]);
        code.or_(rbx, qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, fpcr_location_bits))]);
    };

    // With halt_check_on_back_edges forward links skip the halt check, so indirect branches
    // (the PC is already stored) take it.
    const auto check_halt = [this] {
        if (conf.halt_check_on_back_edges && !conf.enable_cycle_counting) {
            code.cmp(dword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, halt_reason))], 0);
            code.jne(code.GetForceReturnFromRunCodeAddress());
        }
    };

    Xbyak::Label fast_dispatch_cache_miss;
    Xbyak::Label rsb_cache_miss;

    code.align();
    terminal_handler_pop_rsb_hint = code.getCurr<const void*>();
    check_halt();
    calculate_location_descriptor();
    code.mov(eax, dword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, rsb_ptr))]);
    code.sub(eax, 1);
    code.and_(eax, u32(code.GetJitStateInfo().rsb_ptr_mask));
    code.mov(dword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, rsb_ptr))], eax);
    code.cmp(rbx, qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, rsb_location_descriptors)) + rax * sizeof(u64)]);
    if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        code.jne(rsb_cache_miss, code.T_NEAR);
    } else {
        code.jne(code.GetReturnFromRunCodeAddress());
    }
    code.mov(rax, qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, rsb_codeptrs)) + rax * sizeof(u64)]);
    code.jmp(rax);
    PerfMapRegister(terminal_handler_pop_rsb_hint, code.getCurr(), "a64_terminal_handler_pop_rsb_hint");

    if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        code.align();
        terminal_handler_fast_dispatch_hint = code.getCurr<const void*>();
        check_halt();
        calculate_location_descriptor();
        code.jmp(rsb_cache_miss);
        PerfMapRegister(terminal_handler_fast_dispatch_hint, code.getCurr(), "a64_terminal_handler_fast_dispatch_hint");

        code.align();
        terminal_handler_fast_dispatch_hint_rax = code.getCurr<const void*>();
        // Store deferred PC first so halt return and LookupBlock miss both observe exact guest PC.
        code.mov(qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, pc))], rax);
        check_halt();
        code.mov(rbx, rax);
        code.and_(rbx, qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, pc_mask))]);
        code.or_(rbx, qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, fpcr_location_bits))]);
        // Fall through directly into rsb_cache_miss (no unconditional jmp).
        code.L(rsb_cache_miss);
        terminal_handler_fast_dispatch_hint_rbx = code.getCurr<const void*>();
        code.mov(r8, qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, fast_dispatch_table_ptr))]);
        if (code.HasHostFeature(HostFeature::SSE42)) {
            code.xor_(r12d, r12d);
            code.crc32(r12, rbx);
        } else {
            code.mov(r12d, ebx);
        }
        code.and_(r12d, fast_dispatch_table_mask);
        code.lea(r12, ptr[r8 + r12]);
        for (size_t way = 0; way < fast_dispatch_set_size; ++way) {
            const size_t entry = way * sizeof(FastDispatchEntry);
            Xbyak::Label next_way;
            code.cmp(rbx, qword[r12 + entry + offsetof(FastDispatchEntry, location_descriptor)]);
            if (way + 1 < fast_dispatch_set_size) {
                code.jne(next_way);
            } else {
                code.jne(fast_dispatch_cache_miss, code.T_NEAR);
            }
            if (way == 0) {
                code.jmp(ptr[r12 + entry + offsetof(FastDispatchEntry, code_ptr)]);
            } else {
                // Promote hit way to MRU (way 0) by swapping with way 0 so future probes hit way 0.
                code.mov(rdx, qword[r12 + entry + offsetof(FastDispatchEntry, code_ptr)]);
                code.mov(r9, qword[r12 + offsetof(FastDispatchEntry, location_descriptor)]);
                code.mov(r10, qword[r12 + offsetof(FastDispatchEntry, code_ptr)]);
                code.mov(qword[r12 + offsetof(FastDispatchEntry, location_descriptor)], rbx);
                code.mov(qword[r12 + offsetof(FastDispatchEntry, code_ptr)], rdx);
                code.mov(qword[r12 + entry + offsetof(FastDispatchEntry, location_descriptor)], r9);
                code.mov(qword[r12 + entry + offsetof(FastDispatchEntry, code_ptr)], r10);
                code.jmp(rdx);
            }
            code.L(next_way);
        }
        code.L(fast_dispatch_cache_miss);
        // Insert at way 0: the older ways move down one and the last one is dropped.
        for (size_t way = fast_dispatch_set_size - 1; way > 0; --way) {
            const size_t to = way * sizeof(FastDispatchEntry);
            const size_t from = to - sizeof(FastDispatchEntry);
            code.mov(rax, qword[r12 + from + offsetof(FastDispatchEntry, location_descriptor)]);
            code.mov(rcx, qword[r12 + from + offsetof(FastDispatchEntry, code_ptr)]);
            code.mov(qword[r12 + to + offsetof(FastDispatchEntry, location_descriptor)], rax);
            code.mov(qword[r12 + to + offsetof(FastDispatchEntry, code_ptr)], rcx);
        }
        code.mov(qword[r12 + offsetof(FastDispatchEntry, location_descriptor)], rbx);
        if (HostCallReturn(conf)) {
            // Compiling can clear the whole code cache, and the guest call frames hold return
            // addresses into it: drop them first (as the dispatcher does).
            code.mov(rsp, qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, host_stack_base))]);
        }
        code.LookupBlock();
        code.mov(ptr[r12 + offsetof(FastDispatchEntry, code_ptr)], rax);
        code.jmp(rax);
        PerfMapRegister(terminal_handler_fast_dispatch_hint_rax, code.getCurr(), "a64_terminal_handler_fast_dispatch_hint_rax");

#ifndef DYNARMIC_ENABLE_NO_EXECUTE_SUPPORT
        if (!conf.enable_cycle_counting) {
            // Per-callsite monomorphic inline cache miss handler:
            //   rax = raw guest PC (not yet written to A64JitState::pc)
            //   rcx = &InlineCacheEntry::pc
            // On fast_dispatch_table hit: promote MRU, populate [rcx], and jump.
            // On fast_dispatch_table miss: defer to fast_dispatch_cache_miss without touching [rcx]
            // (so LookupBlock() triggering ClearCache() cannot race with an IC slot write).
            code.align();
            terminal_handler_fast_dispatch_ic_miss = code.getCurr<const void*>();
            code.mov(qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, pc))], rax);
            code.cmp(dword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, halt_reason))], 0);
            code.jne(code.GetForceReturnFromRunCodeAddress());
            code.mov(rbx, rax);
            code.and_(rbx, qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, pc_mask))]);
            code.or_(rbx, qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, fpcr_location_bits))]);
            code.mov(r8, qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, fast_dispatch_table_ptr))]);
            if (code.HasHostFeature(HostFeature::SSE42)) {
                code.xor_(r12d, r12d);
                code.crc32(r12, rbx);
            } else {
                code.mov(r12d, ebx);
            }
            code.and_(r12d, fast_dispatch_table_mask);
            code.lea(r12, ptr[r8 + r12]);
            for (size_t way = 0; way < fast_dispatch_set_size; ++way) {
                const size_t entry = way * sizeof(FastDispatchEntry);
                Xbyak::Label next_way;
                code.cmp(rbx, qword[r12 + entry + offsetof(FastDispatchEntry, location_descriptor)]);
                if (way + 1 < fast_dispatch_set_size) {
                    code.jne(next_way);
                } else {
                    code.jne(fast_dispatch_cache_miss, code.T_NEAR);
                }
                code.mov(rdx, qword[r12 + entry + offsetof(FastDispatchEntry, code_ptr)]);
                if (way > 0) {
                    code.mov(r9, qword[r12 + offsetof(FastDispatchEntry, location_descriptor)]);
                    code.mov(r10, qword[r12 + offsetof(FastDispatchEntry, code_ptr)]);
                    code.mov(qword[r12 + offsetof(FastDispatchEntry, location_descriptor)], rbx);
                    code.mov(qword[r12 + offsetof(FastDispatchEntry, code_ptr)], rdx);
                    code.mov(qword[r12 + entry + offsetof(FastDispatchEntry, location_descriptor)], r9);
                    code.mov(qword[r12 + entry + offsetof(FastDispatchEntry, code_ptr)], r10);
                }
                code.mov(qword[rcx + offsetof(InlineCacheEntry, pc)], rax);
                code.mov(qword[rcx + offsetof(InlineCacheEntry, code_ptr)], rdx);
                code.jmp(rdx);
                code.L(next_way);
            }
            PerfMapRegister(terminal_handler_fast_dispatch_ic_miss, code.getCurr(), "a64_terminal_handler_fast_dispatch_ic_miss");
        }
#endif

        code.align();
        fast_dispatch_table_lookup = code.getCurr<FastDispatchEntry& (*)(u64)>();
        code.mov(code.ABI_PARAM2, u64(fast_dispatch_table.data()));
        if (code.HasHostFeature(HostFeature::SSE42)) {
            code.xor_(code.ABI_RETURN.cvt32(), code.ABI_RETURN.cvt32());
            code.crc32(code.ABI_RETURN, code.ABI_PARAM1);
        } else {
            code.mov(code.ABI_RETURN.cvt32(), code.ABI_PARAM1.cvt32());
        }
        code.and_(code.ABI_RETURN.cvt32(), fast_dispatch_table_mask);
        code.lea(code.ABI_RETURN, code.ptr[code.ABI_PARAM2 + code.ABI_RETURN]);
        code.ret();
        PerfMapRegister(fast_dispatch_table_lookup, code.getCurr(), "a64_fast_dispatch_table_lookup");
    }
}

void A64EmitX64::EmitPushRSB(EmitContext& ctx, IR::Inst* inst) {
    if (!conf.HasOptimization(OptimizationFlag::ReturnStackBuffer)) {
        return;
    }
    if (HostCallReturn(conf)) {
        call_return_target = IR::LocationDescriptor{inst->GetArg(0).GetU64()};
        return;
    }

    EmitX64::EmitPushRSB(ctx, inst);
}

void A64EmitX64::EmitA64SetCheckBit(A64EmitContext& ctx, IR::Inst* inst) {
    if (folded_check_bit_src != nullptr && &*ctx.block.instructions.rbegin() == inst) {
        const IR::Inst* const src = folded_check_bit_src;
        folded_check_bit_src = nullptr;
        auto src_args = ctx.reg_alloc.GetArgumentInfo(src);
        switch (src->GetOpcode()) {
        case IR::Opcode::IsZero32: {
            const Xbyak::Reg32 reg = ctx.reg_alloc.UseGpr(code, src_args[0]).cvt32();
            code.test(reg, reg);
            check_bit_fail_cc = CheckBitFailCC::Jnz;
            return;
        }
        case IR::Opcode::IsZero64: {
            const Xbyak::Reg64 reg = ctx.reg_alloc.UseGpr(code, src_args[0]);
            code.test(reg, reg);
            check_bit_fail_cc = CheckBitFailCC::Jnz;
            return;
        }
        case IR::Opcode::TestBit: {
            const Xbyak::Reg64 reg = ctx.reg_alloc.UseGpr(code, src_args[0]);
            const u8 bit = src_args[1].GetImmediateU8();
            if (bit < 8) {
                code.test(reg.cvt8(), u32(1u << bit));
                check_bit_fail_cc = CheckBitFailCC::Jz;
            } else if (bit < 32) {
                code.test(reg.cvt32(), u32(1u << bit));
                check_bit_fail_cc = CheckBitFailCC::Jz;
            } else {
                code.bt(reg, bit);
                check_bit_fail_cc = CheckBitFailCC::Jnc;
            }
            return;
        }
        default:
            UNREACHABLE();
        }
    }

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Reg8 to_store = ctx.reg_alloc.UseGpr(code, args[0]).cvt8();
    // Last instruction of a CheckBit block: only flag-neutral code (the %rbp restore) follows
    // before the terminal, so the bit can travel in ZF instead of the stack slot.
    if (conf.reuse_host_flags && !conf.enable_cycle_counting && !call_return_target &&
        &*ctx.block.instructions.rbegin() == inst &&
        std::holds_alternative<IR::Term::CheckBit>(ctx.block.GetTerminal())) {
        code.test(to_store, to_store);
        check_bit_fail_cc = CheckBitFailCC::Jz;
        return;
    }
    code.mov(CheckBitAddress(), to_store);
}

Xbyak::Address A64EmitX64::CheckBitAddress() const {
    if (HostCallReturn(conf)) {
        return code.byte[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, check_bit))];
    }
    return code.byte[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, check_bit)];
}

// Guest call frame (host_call_return), from the caller's rsp R down:
//   [R - 8]                   host return address: the landing code after the `call`
//   [R - 16]                  location descriptor of the guest return address
//   [R - 16 - shadow, R - 16) shadow space for the host calls the callee makes
// so the callee runs with rsp = R - HostCallFrameSize, 16-byte aligned like R.
void A64EmitX64::EmitHostCall(const IR::LocationDescriptor& return_target) {
    static_assert(HostCallFrameSize == 16 + ABI_SHADOW_SPACE);
    // Too deep (or frames left by returns that did not match): start again from no frames.
    code.cmp(rsp, qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, host_stack_limit))]);
    code.cmovb(rsp, qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, host_stack_base))]);
    Xbyak::Label frame;
    // Use rcx (not rax) so BLR's target PC can remain live in rax for fast_dispatch_hint_rax.
    EmitMovImm64(code, rcx, return_target.Value());
    code.call(frame);
    // Landing: a RET to the return address popped the frame, rsp is R again.
    AddPatchLocation(return_target, PatchKind::Jmp);
    if (const auto next_bb = GetBasicBlock(return_target)) {
        EmitPatchJmp(return_target, next_bb->entrypoint);
    } else {
        EmitPatchJmp(return_target);
    }
    code.L(frame);
    code.lea(rsp, ptr[rsp - (HostCallFrameSize - 8)]);
    code.mov(qword[rsp + ABI_SHADOW_SPACE], rcx);
    // The terminal (the link to the callee) follows.
}

void A64EmitX64::EmitA64GetCFlag(A64EmitContext& ctx, IR::Inst* inst) {
    DEBUG_ASSERT_MSG(!code.nzcv_mem_stale, "dead-NZCV mismatch: GetCFlag reads an elided NZCV");
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr(code).cvt32();
    code.mov(result, dword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, cpsr_nzcv))]);
    code.shr(result, NZCV::x64_c_flag_bit);
    code.and_(result, 1);
    ctx.reg_alloc.DefineValue(code, inst, result);
}

void A64EmitX64::EmitA64GetNZCVRaw(A64EmitContext& ctx, IR::Inst* inst) {
    DEBUG_ASSERT_MSG(!code.nzcv_mem_stale, "dead-NZCV mismatch: GetNZCVRaw reads an elided NZCV");
    const Xbyak::Reg32 nzcv_raw = ctx.reg_alloc.ScratchGpr(code).cvt32();

    code.mov(nzcv_raw, dword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, cpsr_nzcv))]);

    if (code.HasHostFeature(HostFeature::FastBMI2)) {
        const Xbyak::Reg32 tmp = ctx.reg_alloc.ScratchGpr(code).cvt32();
        code.mov(tmp, NZCV::x64_mask);
        code.pext(nzcv_raw, nzcv_raw, tmp);
        code.shl(nzcv_raw, 28);
    } else {
        code.and_(nzcv_raw, NZCV::x64_mask);
        code.imul(nzcv_raw, nzcv_raw, NZCV::from_x64_multiplier);
        code.and_(nzcv_raw, NZCV::arm_mask);
    }

    ctx.reg_alloc.DefineValue(code, inst, nzcv_raw);
}

void A64EmitX64::EmitA64SetNZCVRaw(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Reg32 nzcv_raw = ctx.reg_alloc.UseScratchGpr(code, args[0]).cvt32();

    code.shr(nzcv_raw, 28);
    if (code.HasHostFeature(HostFeature::FastBMI2)) {
        const Xbyak::Reg32 tmp = ctx.reg_alloc.ScratchGpr(code).cvt32();
        code.mov(tmp, NZCV::x64_mask);
        code.pdep(nzcv_raw, nzcv_raw, tmp);
    } else {
        code.imul(nzcv_raw, nzcv_raw, NZCV::to_x64_multiplier);
        code.and_(nzcv_raw, NZCV::x64_mask);
    }
    code.mov(dword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, cpsr_nzcv))], nzcv_raw);
    code.nzcv_mem_stale = false;
}

void A64EmitX64::EmitA64SetNZCV(A64EmitContext& ctx, IR::Inst* inst) {
    // Stored right after the Add/Sub/And or FPCompare that set it (nothing emitted in between):
    // the host flags stay equal to the guest NZCV until the next flag-changing instruction.
    const bool flags_live = conf.reuse_host_flags && code.nzcv_flags_pos != nullptr && code.nzcv_flags_pos == code.getCurr() &&
                            !inst->GetArg(0).IsImmediate() && code.nzcv_flags_inst == static_cast<const void*>(inst->GetArg(0).GetInst());
    const bool fp_flags_live = conf.reuse_host_flags && code.nzcv_fp_flags_pos != nullptr && code.nzcv_fp_flags_pos == code.getCurr() &&
                               !inst->GetArg(0).IsImmediate() && code.nzcv_fp_flags_inst == static_cast<const void*>(inst->GetArg(0).GetInst());
    if (code.IsDeadNZCV(inst)) {
        // Producer skipped NZCV materialization; propagate live host flags with zero instructions.
        code.nzcv_live_pos = flags_live ? code.getCurr() : nullptr;
        code.nzcv_live_cf_inverted = flags_live ? code.nzcv_cf_inverted : false;
        code.nzcv_fp_live_pos = fp_flags_live ? code.getCurr() : nullptr;
        code.nzcv_mem_stale = true;
        return;
    }
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Reg32 to_store = ctx.reg_alloc.UseGpr(code, args[0]).cvt32();
    code.mov(dword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, cpsr_nzcv))], to_store);
    code.nzcv_mem_stale = false;
    code.nzcv_live_pos = flags_live ? code.getCurr() : nullptr;
    code.nzcv_live_cf_inverted = false;
    code.nzcv_fp_live_pos = fp_flags_live ? code.getCurr() : nullptr;
}

void A64EmitX64::EmitA64GetW(A64EmitContext& ctx, IR::Inst* inst) {
    const bool flags_live = code.nzcv_live_pos != nullptr && code.nzcv_live_pos == code.getCurr();
    const bool fp_flags_live = code.nzcv_fp_live_pos != nullptr && code.nzcv_fp_live_pos == code.getCurr();
    const A64::Reg reg = inst->GetArg(0).GetA64RegRef();
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr(code).cvt32();

    code.mov(result, dword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, reg) + sizeof(u64) * static_cast<size_t>(reg))]);
    ctx.reg_alloc.DefineValue(code, inst, result);
    if (flags_live) code.nzcv_live_pos = code.getCurr();
    if (fp_flags_live) code.nzcv_fp_live_pos = code.getCurr();
}

void A64EmitX64::EmitA64GetX(A64EmitContext& ctx, IR::Inst* inst) {
    const bool flags_live = code.nzcv_live_pos != nullptr && code.nzcv_live_pos == code.getCurr();
    const bool fp_flags_live = code.nzcv_fp_live_pos != nullptr && code.nzcv_fp_live_pos == code.getCurr();
    const A64::Reg reg = inst->GetArg(0).GetA64RegRef();
    const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr(code);

    code.mov(result, qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, reg) + sizeof(u64) * static_cast<size_t>(reg))]);
    ctx.reg_alloc.DefineValue(code, inst, result);
    if (flags_live) code.nzcv_live_pos = code.getCurr();
    if (fp_flags_live) code.nzcv_fp_live_pos = code.getCurr();
}

void A64EmitX64::EmitA64GetS(A64EmitContext& ctx, IR::Inst* inst) {
    const bool flags_live = code.nzcv_live_pos != nullptr && code.nzcv_live_pos == code.getCurr();
    const bool fp_flags_live = code.nzcv_fp_live_pos != nullptr && code.nzcv_fp_live_pos == code.getCurr();
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = dword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, vec) + sizeof(u64) * 2 * static_cast<size_t>(vec))];

    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm(code);
    if (code.HasHostFeature(HostFeature::AVX)) {
        code.vmovd(result, addr);
    } else {
        code.movd(result, addr);
    }
    ctx.reg_alloc.DefineValue(code, inst, result);
    code.MarkUpper96Zero(inst);
    if (flags_live) code.nzcv_live_pos = code.getCurr();
    if (fp_flags_live) code.nzcv_fp_live_pos = code.getCurr();
}

void A64EmitX64::EmitA64GetD(A64EmitContext& ctx, IR::Inst* inst) {
    const bool flags_live = code.nzcv_live_pos != nullptr && code.nzcv_live_pos == code.getCurr();
    const bool fp_flags_live = code.nzcv_fp_live_pos != nullptr && code.nzcv_fp_live_pos == code.getCurr();
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, vec) + sizeof(u64) * 2 * static_cast<size_t>(vec))];

    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm(code);
    if (code.HasHostFeature(HostFeature::AVX)) {
        code.vmovq(result, addr);
    } else {
        code.movq(result, addr);
    }
    ctx.reg_alloc.DefineValue(code, inst, result);
    code.MarkUpper64Zero(inst);
    if (flags_live) code.nzcv_live_pos = code.getCurr();
    if (fp_flags_live) code.nzcv_fp_live_pos = code.getCurr();
}

void A64EmitX64::EmitA64GetQ(A64EmitContext& ctx, IR::Inst* inst) {
    const bool flags_live = code.nzcv_live_pos != nullptr && code.nzcv_live_pos == code.getCurr();
    const bool fp_flags_live = code.nzcv_fp_live_pos != nullptr && code.nzcv_fp_live_pos == code.getCurr();
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto base = code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, vec) + sizeof(u64) * 2 * static_cast<size_t>(vec));

    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm(code);
    const u8 narrow = code.NarrowedGetQWidth(inst);
    if (narrow == 32) {
        if (code.HasHostFeature(HostFeature::AVX)) {
            code.vmovd(result, dword[base]);
        } else {
            code.movd(result, dword[base]);
        }
        code.MarkUpper96Zero(inst);
    } else if (narrow == 64) {
        if (code.HasHostFeature(HostFeature::AVX)) {
            code.vmovq(result, qword[base]);
        } else {
            code.movq(result, qword[base]);
        }
        code.MarkUpper64Zero(inst);
    } else {
        if (code.HasHostFeature(HostFeature::AVX)) {
            code.vmovaps(result, xword[base]);
        } else {
            code.movaps(result, xword[base]);
        }
    }
    ctx.reg_alloc.DefineValue(code, inst, result);
    if (flags_live) code.nzcv_live_pos = code.getCurr();
    if (fp_flags_live) code.nzcv_fp_live_pos = code.getCurr();
}

void A64EmitX64::EmitA64GetSP(A64EmitContext& ctx, IR::Inst* inst) {
    const bool flags_live = code.nzcv_live_pos != nullptr && code.nzcv_live_pos == code.getCurr();
    const bool fp_flags_live = code.nzcv_fp_live_pos != nullptr && code.nzcv_fp_live_pos == code.getCurr();
    const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr(code);
    code.mov(result, qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, sp))]);
    ctx.reg_alloc.DefineValue(code, inst, result);
    if (flags_live) code.nzcv_live_pos = code.getCurr();
    if (fp_flags_live) code.nzcv_fp_live_pos = code.getCurr();
}

void A64EmitX64::EmitA64GetFPCR(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr(code).cvt32();
    code.mov(result, dword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, fpcr))]);
    ctx.reg_alloc.DefineValue(code, inst, result);
}

static u32 GetFPSRImpl(A64JitState* jit_state) {
    return jit_state->GetFpsr();
}

void A64EmitX64::EmitA64GetFPSR(A64EmitContext& ctx, IR::Inst* inst) {
    ctx.reg_alloc.HostCall(code, inst);
    code.lea(code.ABI_PARAM1, ptr[code.ABI_JIT_PTR - A64JitState::JIT_STATE_BIAS]);
    code.stmxcsr(code.dword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, guest_MXCSR))]);
    code.CallFunction(GetFPSRImpl);
}

void A64EmitX64::EmitA64SetW(A64EmitContext& ctx, IR::Inst* inst) {
    // Only movs below (guarding 64-bit imm load that could emit xor): live host flags stay live.
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool neutral = args[1].FitsInImmediateS32() || !args[1].IsImmediate();
    const bool flags_live = neutral && code.nzcv_live_pos != nullptr && code.nzcv_live_pos == code.getCurr();
    const bool fp_flags_live = neutral && code.nzcv_fp_live_pos != nullptr && code.nzcv_fp_live_pos == code.getCurr();
    const A64::Reg reg = inst->GetArg(0).GetA64RegRef();
    const auto addr = qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, reg) + sizeof(u64) * static_cast<size_t>(reg))];
    if (args[1].FitsInImmediateS32()) {
        code.mov(addr, args[1].GetImmediateS32());
    } else if (conf.elide_redundant_zext && !args[1].IsImmediate() && IsZeroExtendedU32Producer(args[1].GetInst())) {
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseGpr(code, args[1]);
        code.mov(addr, to_store);
    } else {
        // TODO: zext tracking, xmm variant
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseScratchGpr(code, args[1]);
        code.mov(to_store.cvt32(), to_store.cvt32());
        code.mov(addr, to_store);
    }
    if (flags_live) code.nzcv_live_pos = code.getCurr();
    if (fp_flags_live) code.nzcv_fp_live_pos = code.getCurr();
}

void A64EmitX64::EmitA64SetX(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool neutral = args[1].FitsInImmediateS32() || !args[1].IsImmediate();
    const bool flags_live = neutral && code.nzcv_live_pos != nullptr && code.nzcv_live_pos == code.getCurr();
    const bool fp_flags_live = neutral && code.nzcv_fp_live_pos != nullptr && code.nzcv_fp_live_pos == code.getCurr();
    const A64::Reg reg = inst->GetArg(0).GetA64RegRef();
    const auto addr = qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, reg) + sizeof(u64) * static_cast<size_t>(reg))];
    if (args[1].FitsInImmediateS32()) {
        code.mov(addr, args[1].GetImmediateS32());
    } else if (args[1].IsInXmm(ctx.reg_alloc)) {
        const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(code, args[1]);
        code.movq(addr, to_store);
    } else {
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseGpr(code, args[1]);
        code.mov(addr, to_store);
    }
    if (flags_live) code.nzcv_live_pos = code.getCurr();
    if (fp_flags_live) code.nzcv_fp_live_pos = code.getCurr();
}

void A64EmitX64::EmitA64SetS(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool neutral = !args[1].IsImmediate();
    const bool flags_live = neutral && code.nzcv_live_pos != nullptr && code.nzcv_live_pos == code.getCurr();
    const bool fp_flags_live = neutral && code.nzcv_fp_live_pos != nullptr && code.nzcv_fp_live_pos == code.getCurr();
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = xword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, vec) + sizeof(u64) * 2 * static_cast<size_t>(vec))];

    if (!args[1].IsImmediate()) {
        const IR::Inst* val = args[1].GetInst();
        const auto op = val->GetOpcode();
        bool upper_96_zero =
            code.IsUpper96Zero(val) ||
            op == IR::Opcode::A64GetS ||
            op == IR::Opcode::ZeroVector ||
            op == IR::Opcode::FPFixedS32ToSingle ||
            op == IR::Opcode::FPFixedU32ToSingle ||
            op == IR::Opcode::FPFixedS64ToSingle ||
            op == IR::Opcode::FPFixedU64ToSingle ||
            (op == IR::Opcode::A64ReadMemory32 && args[1].IsInXmm(ctx.reg_alloc));
        if (!upper_96_zero && op == IR::Opcode::ZeroExtendLongToQuad) {
            const IR::Value zarg = val->GetArg(0);
            if (zarg.IsImmediate()) {
                upper_96_zero = (zarg.GetImmediateAsU64() >> 32) == 0;
            } else {
                const auto zop = zarg.GetInst()->GetOpcode();
                upper_96_zero = zop == IR::Opcode::ZeroExtendWordToLong ||
                                zop == IR::Opcode::ZeroExtendHalfToLong ||
                                zop == IR::Opcode::ZeroExtendByteToLong;
            }
        }
        if (upper_96_zero) {
            const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(code, args[1]);
            if (code.HasHostFeature(HostFeature::AVX)) {
                code.vmovaps(addr, to_store);
            } else {
                code.movaps(addr, to_store);
            }
            if (flags_live) code.nzcv_live_pos = code.getCurr();
            if (fp_flags_live) code.nzcv_fp_live_pos = code.getCurr();
            return;
        }
    }

    const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(code, args[1]);
    if (code.HasHostFeature(HostFeature::AVX)) {
        code.vinsertps(xmm0, to_store, to_store, 0b00'00'1110);
        code.vmovaps(addr, xmm0);
    } else {
        code.pxor(xmm0, xmm0);
        code.movss(xmm0, to_store);
        code.movaps(addr, xmm0);
    }
    if (flags_live) code.nzcv_live_pos = code.getCurr();
    if (fp_flags_live) code.nzcv_fp_live_pos = code.getCurr();
}

void A64EmitX64::EmitA64SetD(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool neutral = !args[1].IsImmediate();
    const bool flags_live = neutral && code.nzcv_live_pos != nullptr && code.nzcv_live_pos == code.getCurr();
    const bool fp_flags_live = neutral && code.nzcv_fp_live_pos != nullptr && code.nzcv_fp_live_pos == code.getCurr();
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = xword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, vec) + sizeof(u64) * 2 * static_cast<size_t>(vec))];

    if (!args[1].IsImmediate()) {
        const IR::Inst* val = args[1].GetInst();
        const auto op = val->GetOpcode();
        if (code.IsUpper64Zero(val) ||
            op == IR::Opcode::VectorZeroUpper || op == IR::Opcode::ZeroExtendLongToQuad ||
            op == IR::Opcode::VectorZeroExtend64 ||
            op == IR::Opcode::A64GetD || op == IR::Opcode::A64GetS || op == IR::Opcode::ZeroVector) {
            const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(code, args[1]);
            if (code.HasHostFeature(HostFeature::AVX)) {
                code.vmovaps(addr, to_store);
            } else {
                code.movaps(addr, to_store);
            }
            if (flags_live) code.nzcv_live_pos = code.getCurr();
            if (fp_flags_live) code.nzcv_fp_live_pos = code.getCurr();
            return;
        }
    }
    const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(code, args[1]);
    if (code.HasHostFeature(HostFeature::AVX)) {
        code.vmovq(xmm0, to_store);
        code.vmovaps(addr, xmm0);
    } else {
        code.movq(xmm0, to_store);
        code.movaps(addr, xmm0);
    }
    if (flags_live) code.nzcv_live_pos = code.getCurr();
    if (fp_flags_live) code.nzcv_fp_live_pos = code.getCurr();
}

void A64EmitX64::EmitA64SetQ(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = xword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, vec) + sizeof(u64) * 2 * static_cast<size_t>(vec))];

    if (!code.folded_setq_zexts.empty()) {
        if (const auto* folded = code.FindFoldedSetQZext(inst)) {
            PreserveLiveFlags preserve_flags{code};
            const auto* src_wrap = static_cast<const IR::Inst*>(folded->width == 32 ? folded->zw : folded->zq);
            auto zargs = ctx.reg_alloc.GetArgumentInfo(src_wrap);
            const bool has_avx = code.HasHostFeature(HostFeature::AVX);
            if (folded->width == 32) {
                if (zargs[0].IsInXmm(ctx.reg_alloc)) {
                    const Xbyak::Xmm src = ctx.reg_alloc.UseXmm(code, zargs[0]);
                    if (code.IsUpper96Zero(zargs[0].GetInst())) {
                        if (has_avx) code.vmovaps(addr, src);
                        else code.movaps(addr, src);
                    } else if (has_avx) {
                        code.vinsertps(xmm0, src, src, 0b00'00'1110);
                        code.vmovaps(addr, xmm0);
                    } else {
                        code.pxor(xmm0, xmm0);
                        code.movss(xmm0, src);
                        code.movaps(addr, xmm0);
                    }
                } else if (zargs[0].IsInGpr(ctx.reg_alloc)) {
                    const Xbyak::Reg32 src = ctx.reg_alloc.UseGpr(code, zargs[0]).cvt32();
                    if (has_avx) {
                        code.vmovd(xmm0, src);
                        code.vmovaps(addr, xmm0);
                    } else {
                        code.movd(xmm0, src);
                        code.movaps(addr, xmm0);
                    }
                } else {
                    const Xbyak::Xmm src = ctx.reg_alloc.UseXmm(code, zargs[0]);
                    if (has_avx) {
                        code.vinsertps(xmm0, src, src, 0b00'00'1110);
                        code.vmovaps(addr, xmm0);
                    } else {
                        code.pxor(xmm0, xmm0);
                        code.movss(xmm0, src);
                        code.movaps(addr, xmm0);
                    }
                }
            } else {
                if (zargs[0].IsInXmm(ctx.reg_alloc)) {
                    const Xbyak::Xmm src = ctx.reg_alloc.UseXmm(code, zargs[0]);
                    if (code.IsUpper64Zero(zargs[0].GetInst())) {
                        if (has_avx) code.vmovaps(addr, src);
                        else code.movaps(addr, src);
                    } else if (has_avx) {
                        code.vmovq(xmm0, src);
                        code.vmovaps(addr, xmm0);
                    } else {
                        code.movq(xmm0, src);
                        code.movaps(addr, xmm0);
                    }
                } else if (zargs[0].IsInGpr(ctx.reg_alloc)) {
                    const Xbyak::Reg64 src = ctx.reg_alloc.UseGpr(code, zargs[0]);
                    if (has_avx) {
                        code.vmovq(xmm0, src);
                        code.vmovaps(addr, xmm0);
                    } else {
                        code.movq(xmm0, src);
                        code.movaps(addr, xmm0);
                    }
                } else {
                    const Xbyak::Xmm src = ctx.reg_alloc.UseXmm(code, zargs[0]);
                    if (has_avx) {
                        code.vmovq(xmm0, src);
                        code.vmovaps(addr, xmm0);
                    } else {
                        code.movq(xmm0, src);
                        code.movaps(addr, xmm0);
                    }
                }
            }
            return;
        }
    }

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool neutral = !args[1].IsImmediate();
    const bool flags_live = neutral && code.nzcv_live_pos != nullptr && code.nzcv_live_pos == code.getCurr();
    const bool fp_flags_live = neutral && code.nzcv_fp_live_pos != nullptr && code.nzcv_fp_live_pos == code.getCurr();

    const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(code, args[1]);
    if (code.HasHostFeature(HostFeature::AVX)) {
        code.vmovaps(addr, to_store);
    } else {
        code.movaps(addr, to_store);
    }
    if (flags_live) code.nzcv_live_pos = code.getCurr();
    if (fp_flags_live) code.nzcv_fp_live_pos = code.getCurr();
}

void A64EmitX64::EmitA64SetSP(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool neutral = args[0].FitsInImmediateS32() || !args[0].IsImmediate();
    const bool flags_live = neutral && code.nzcv_live_pos != nullptr && code.nzcv_live_pos == code.getCurr();
    const bool fp_flags_live = neutral && code.nzcv_fp_live_pos != nullptr && code.nzcv_fp_live_pos == code.getCurr();
    const auto addr = qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, sp))];
    if (args[0].FitsInImmediateS32()) {
        code.mov(addr, args[0].GetImmediateS32());
    } else if (args[0].IsInXmm(ctx.reg_alloc)) {
        const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(code, args[0]);
        code.movq(addr, to_store);
    } else {
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseGpr(code, args[0]);
        code.mov(addr, to_store);
    }
    if (flags_live) code.nzcv_live_pos = code.getCurr();
    if (fp_flags_live) code.nzcv_fp_live_pos = code.getCurr();
}

static void SetFPCRImpl(A64JitState* jit_state, u32 value) {
    jit_state->SetFpcr(value);
}

void A64EmitX64::EmitA64SetFPCR(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.reg_alloc.HostCall(code, nullptr, {}, args[0]);
    code.lea(code.ABI_PARAM1, ptr[code.ABI_JIT_PTR - A64JitState::JIT_STATE_BIAS]);
    code.CallFunction(SetFPCRImpl);
    code.ldmxcsr(code.dword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, guest_MXCSR))]);
}

static void SetFPSRImpl(A64JitState* jit_state, u32 value) {
    jit_state->SetFpsr(value);
}

void A64EmitX64::EmitA64SetFPSR(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.reg_alloc.HostCall(code, nullptr, {}, args[0]);
    code.lea(code.ABI_PARAM1, ptr[code.ABI_JIT_PTR - A64JitState::JIT_STATE_BIAS]);
    code.CallFunction(SetFPSRImpl);
    code.ldmxcsr(code.dword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, guest_MXCSR))]);
}

void A64EmitX64::EmitA64SetPC(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const auto addr = qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, pc))];
    const bool is_leaf_last =
        !args[0].IsImmediate() && inst == &ctx.block.instructions.back() &&
        !conf.enable_cycle_counting && conf.omit_block_frame &&
        std::holds_alternative<IR::Term::LeafTerminal>(ctx.block.terminal);
    const bool is_pop_rsb = is_leaf_last &&
        std::holds_alternative<IR::Term::PopRSBHint>(std::get<IR::Term::LeafTerminal>(ctx.block.terminal));
    const bool is_fast_dispatch = is_leaf_last &&
        std::holds_alternative<IR::Term::FastDispatchHint>(std::get<IR::Term::LeafTerminal>(ctx.block.terminal));
    if (is_pop_rsb || is_fast_dispatch) {
        const bool defer_pc_store =
            !ctx.IsSingleStep() && conf.HasOptimization(OptimizationFlag::FastDispatch) &&
            (is_fast_dispatch ||
             (is_pop_rsb && HostCallReturn(conf) && conf.HasOptimization(OptimizationFlag::ReturnStackBuffer)));
        ctx.reg_alloc.Use(code, args[0], HostLoc::RAX);
        if (!defer_pc_store) {
            code.mov(addr, rax);
        }
        pc_in_rax_pos = code.getCurr();
        return;
    }
    if (args[0].FitsInImmediateS32()) {
        code.mov(addr, args[0].GetImmediateS32());
    } else if (args[0].IsInXmm(ctx.reg_alloc)) {
        const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(code, args[0]);
        if (code.HasHostFeature(HostFeature::AVX)) {
            code.vmovq(addr, to_store);
        } else {
            code.movq(addr, to_store);
        }
    } else {
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseGpr(code, args[0]);
        code.mov(addr, to_store);
    }
}

void A64EmitX64::EmitA64CallSupervisor(A64EmitContext& ctx, IR::Inst* inst) {
    const u32 raw_imm = inst->GetArg(0).GetU32();
    const bool inline_noop_svc = (raw_imm & 0x8000'0000u) != 0;
    const bool inline_check_halt = (raw_imm & 0x4000'0000u) != 0;
    const u32 imm = raw_imm & 0xFFFFu;

    if (inline_noop_svc) {
        (void)ctx.reg_alloc.GetArgumentInfo(inst);
        code.mov(code.byte[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, exclusive_state))], u8(0));
        const Xbyak::Reg64 ptr_reg = ctx.reg_alloc.ScratchGpr(code);
        Xbyak::Label skip_entered;
        code.mov(ptr_reg, qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, entered_kernel_ptr))]);
        code.test(ptr_reg, ptr_reg);
        code.jz(skip_entered);
        code.mov(code.byte[ptr_reg], u8(1));
        code.L(skip_entered);
        if (imm == 0x1Eu) {
            svc_0x1e_cntpct_pending = true;
        }
        return;
    }

    ctx.reg_alloc.HostCall(code, nullptr);
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(args[0].IsImmediate());
    void (*fast_fn)(void*) = nullptr;
    switch (imm) {
    case 0x0B: fast_fn = conf.fast_svc_0b; break;
    case 0x1A: fast_fn = conf.fast_svc_1a; break;
    case 0x1B: fast_fn = conf.fast_svc_1b; break;
    case 0x1D: fast_fn = conf.fast_svc_1d; break;
    default: break;
    }
    if (fast_fn != nullptr) {
        code.mov(code.ABI_PARAM1, reinterpret_cast<u64>(conf.callbacks));
        code.CallFunction(fast_fn);
    } else {
        Devirtualize<&A64::UserCallbacks::CallSVC>(conf.callbacks).EmitCall(code, [&](RegList param) {
            code.mov(param[0], imm);
        });
    }
    // The kernel would have to execute ERET to get here, which would clear exclusive state.
    code.mov(code.byte[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, exclusive_state))], u8(0));
    if (inline_check_halt) {
        code.cmp(dword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, halt_reason))], 0);
        code.jne(code.GetForceReturnFromRunCodeAddress());
    }
}

void A64EmitX64::EmitA64ExceptionRaised(A64EmitContext& ctx, IR::Inst* inst) {
    ctx.reg_alloc.HostCall(code, nullptr);
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(args[0].IsImmediate() && args[1].IsImmediate());
    const u64 pc = args[0].GetImmediateU64();
    const u64 exception = args[1].GetImmediateU64();
    Devirtualize<&A64::UserCallbacks::ExceptionRaised>(conf.callbacks).EmitCall(code, [&](RegList param) {
        code.mov(param[0], pc);
        code.mov(param[1], exception);
    });
}

void A64EmitX64::EmitA64DataCacheOperationRaised(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.reg_alloc.HostCall(code, nullptr, {}, args[1], args[2]);
    Devirtualize<&A64::UserCallbacks::DataCacheOperationRaised>(conf.callbacks).EmitCall(code);
}

void A64EmitX64::EmitA64InstructionCacheOperationRaised(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.reg_alloc.HostCall(code, nullptr, {}, args[0], args[1]);
    Devirtualize<&A64::UserCallbacks::InstructionCacheOperationRaised>(conf.callbacks).EmitCall(code);
}

void A64EmitX64::EmitA64DataSynchronizationBarrier(A64EmitContext&, IR::Inst*) {
#ifdef _WIN32
    code.lock();
    code.add(code.dword[code.rsp], 0);
#else
    code.mfence();
    code.lfence();
#endif
}

void A64EmitX64::EmitA64DataMemoryBarrier(A64EmitContext&, IR::Inst*) {
#ifdef _WIN32
    code.lock();
    code.add(code.dword[code.rsp], 0);
#else
    code.mfence();
#endif
}

void A64EmitX64::EmitA64InstructionSynchronizationBarrier(A64EmitContext& ctx, IR::Inst*) {
    if (!conf.hook_isb) {
        return;
    }

    ctx.reg_alloc.HostCall(code, nullptr);
    Devirtualize<&A64::UserCallbacks::InstructionSynchronizationBarrierRaised>(conf.callbacks).EmitCall(code);
}

void A64EmitX64::EmitA64GetCNTFRQ(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr(code).cvt32();
    code.mov(result, conf.cntfrq_el0);
    ctx.reg_alloc.DefineValue(code, inst, result);
}

void A64EmitX64::GenCntpctFallback() {
    if (!conf.wall_clock_cntpct || !conf.inline_cntpct_mode || !conf.inline_cntpct_factor) {
        return;
    }
    code.align();
    cntpct_fallback = code.getCurr();
    ABI_PushCallerSaveRegistersAndAdjustStackExcept(code, HostLoc::RDX);
    Devirtualize<&A64::UserCallbacks::GetCNTPCT>(conf.callbacks).EmitCall(code);
    code.mov(rdx, rax);
    ABI_PopCallerSaveRegistersAndAdjustStackExcept(code, HostLoc::RDX);
    code.ret();
    PerfMapRegister(cntpct_fallback, code.getCurr(), "a64_cntpct_fallback");
}

void A64EmitX64::EmitA64GetCNTPCT(A64EmitContext& ctx, IR::Inst* inst) {
    const bool skip_spin_pause = std::exchange(svc_0x1e_cntpct_pending, false);
    if (conf.wall_clock_cntpct && conf.inline_cntpct_rdtsc_factor != nullptr) {
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RAX);
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RDX);
        // ARMv8 defines MRS CNTPCT_EL0 as non-serializing (guest uses ISB when needed), so omit
        // serializing lfence before rdtsc and load the factor/last-tick directly from A64JitState.
        code.rdtsc();
        code.shl(rdx, 32);
        code.or_(rdx, rax);
        if (code.HasHostFeature(HostFeature::BMI2)) {
            code.mulx(rdx, rax, qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, cntpct_rdtsc_factor))]);
        } else {
            code.mov(rax, rdx);
            code.mul(qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, cntpct_rdtsc_factor))]);
        }
        if (!skip_spin_pause && conf.inline_cntpct_last != nullptr &&
            conf.inline_cntpct_spin_ticks != 0 && conf.inline_cntpct_pause_count != 0) {
            SharedLabel done = ctx.GenSharedLabel();
            auto& cold_emits = code.HasFarCode() ? ctx.far_deferred_emits : ctx.deferred_emits;
            code.mov(rax, rdx);
            code.sub(rax, qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, last_cntpct))]);
            code.mov(qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, last_cntpct))], rdx);
            if (conf.inline_cntpct_pause_streak > 1) {
                // Pause once every inline_cntpct_pause_streak consecutive tight reads, then start over.
                SharedLabel far_reset_streak = ctx.GenSharedLabel();
                SharedLabel far_do_pause = ctx.GenSharedLabel();
                code.cmp(rax, u32(conf.inline_cntpct_spin_ticks));
                code.jae(*far_reset_streak, code.T_NEAR);
                code.mov(eax, dword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, cntpct_tight_streak))]);
                code.inc(eax);
                code.cmp(eax, conf.inline_cntpct_pause_streak);
                code.jae(*far_do_pause, code.T_NEAR);
                code.mov(dword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, cntpct_tight_streak))], eax);
                code.L(*done);
                cold_emits.emplace_back([this, far_reset_streak, far_do_pause, done] {
                    code.L(*far_reset_streak);
                    code.mov(dword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, cntpct_tight_streak))], u32(0));
                    code.jmp(*done, code.T_NEAR);
                    code.L(*far_do_pause);
                    code.mov(dword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, cntpct_tight_streak))], u32(0));
                    for (u8 i = 0; i < conf.inline_cntpct_pause_count; ++i) {
                        code.pause();
                    }
                    code.jmp(*done, code.T_NEAR);
                });
            } else {
                SharedLabel far_do_pause = ctx.GenSharedLabel();
                code.cmp(rax, u32(conf.inline_cntpct_spin_ticks));
                code.jb(*far_do_pause, code.T_NEAR);
                code.L(*done);
                cold_emits.emplace_back([this, far_do_pause, done] {
                    code.L(*far_do_pause);
                    for (u8 i = 0; i < conf.inline_cntpct_pause_count; ++i) {
                        code.pause();
                    }
                    code.jmp(*done, code.T_NEAR);
                });
            }
        }
        ctx.reg_alloc.DefineValue(code, inst, rdx);
        return;
    }
    if (cntpct_fallback) {
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RAX);
        const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr(code, HostLoc::RDX);
        const Xbyak::Reg64 tmp = ctx.reg_alloc.ScratchGpr(code);
        Xbyak::Label fallback;
        Xbyak::Label done;
        code.mov(tmp, reinterpret_cast<u64>(conf.inline_cntpct_mode));
        code.cmp(dword[tmp], 0);
        code.jne(fallback, code.T_NEAR);
        code.lfence();
        code.rdtsc();
        code.lfence();
        code.shl(rdx, 32);
        code.or_(rax, rdx);
        code.mov(tmp, reinterpret_cast<u64>(conf.inline_cntpct_factor));
        code.mul(qword[tmp]);
        if (conf.inline_cntpct_last) {
            code.mov(tmp, reinterpret_cast<u64>(conf.inline_cntpct_last));
            if (conf.inline_cntpct_spin_ticks != 0) {
                Xbyak::Label no_pause;
                code.mov(rax, rdx);
                code.sub(rax, qword[tmp]);
                code.cmp(rax, static_cast<u32>(conf.inline_cntpct_spin_ticks));
                code.jae(no_pause);
                code.pause();
                code.pause();
                code.L(no_pause);
            }
            code.mov(qword[tmp], rdx);
        }
        code.jmp(done);
        code.L(fallback);
        code.call(cntpct_fallback);
        code.L(done);
        ctx.reg_alloc.DefineValue(code, inst, result);
        return;
    }
    ctx.reg_alloc.HostCall(code, inst);
    if (!conf.wall_clock_cntpct) {
        code.UpdateTicks();
    }
    Devirtualize<&A64::UserCallbacks::GetCNTPCT>(conf.callbacks).EmitCall(code);
}

void A64EmitX64::EmitA64GetCTR(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr(code).cvt32();
    code.mov(result, conf.ctr_el0);
    ctx.reg_alloc.DefineValue(code, inst, result);
}

void A64EmitX64::EmitA64GetDCZID(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr(code).cvt32();
    code.mov(result, conf.dczid_el0);
    ctx.reg_alloc.DefineValue(code, inst, result);
}

void A64EmitX64::EmitA64GetTPIDR(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.inline_tpidr_in_jit_state) {
        const bool flags_live = code.nzcv_live_pos != nullptr && code.nzcv_live_pos == code.getCurr();
        const bool fp_flags_live = code.nzcv_fp_live_pos != nullptr && code.nzcv_fp_live_pos == code.getCurr();
        const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr(code);
        code.mov(result, qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, tpidr_el0))]);
        ctx.reg_alloc.DefineValue(code, inst, result);
        if (flags_live) code.nzcv_live_pos = code.getCurr();
        if (fp_flags_live) code.nzcv_fp_live_pos = code.getCurr();
        return;
    }
    const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr(code);
    if (conf.tpidr_el0) {
        code.mov(result, u64(conf.tpidr_el0));
        code.mov(result, qword[result]);
    } else {
        code.xor_(result.cvt32(), result.cvt32());
    }
    ctx.reg_alloc.DefineValue(code, inst, result);
}

void A64EmitX64::EmitA64GetTPIDRRO(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.inline_tpidr_in_jit_state) {
        const bool flags_live = code.nzcv_live_pos != nullptr && code.nzcv_live_pos == code.getCurr();
        const bool fp_flags_live = code.nzcv_fp_live_pos != nullptr && code.nzcv_fp_live_pos == code.getCurr();
        const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr(code);
        code.mov(result, qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, tpidrro_el0))]);
        ctx.reg_alloc.DefineValue(code, inst, result);
        if (flags_live) code.nzcv_live_pos = code.getCurr();
        if (fp_flags_live) code.nzcv_fp_live_pos = code.getCurr();
        return;
    }
    const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr(code);
    if (conf.tpidrro_el0) {
        code.mov(result, u64(conf.tpidrro_el0));
        code.mov(result, qword[result]);
    } else {
        code.xor_(result.cvt32(), result.cvt32());
    }
    ctx.reg_alloc.DefineValue(code, inst, result);
}

void A64EmitX64::EmitA64SetTPIDR(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (conf.inline_tpidr_in_jit_state) {
        const bool neutral = args[0].FitsInImmediateS32() || !args[0].IsImmediate();
        const bool flags_live = neutral && code.nzcv_live_pos != nullptr && code.nzcv_live_pos == code.getCurr();
        const bool fp_flags_live = neutral && code.nzcv_fp_live_pos != nullptr && code.nzcv_fp_live_pos == code.getCurr();
        const auto addr = qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, tpidr_el0))];
        if (args[0].FitsInImmediateS32()) {
            code.mov(addr, args[0].GetImmediateS32());
        } else {
            const Xbyak::Reg64 value = ctx.reg_alloc.UseGpr(code, args[0]);
            code.mov(addr, value);
        }
        if (flags_live) code.nzcv_live_pos = code.getCurr();
        if (fp_flags_live) code.nzcv_fp_live_pos = code.getCurr();
        return;
    }
    const Xbyak::Reg64 value = ctx.reg_alloc.UseGpr(code, args[0]);
    const Xbyak::Reg64 addr = ctx.reg_alloc.ScratchGpr(code);
    if (conf.tpidr_el0) {
        code.mov(addr, u64(conf.tpidr_el0));
        code.mov(qword[addr], value);
    }
}

std::string A64EmitX64::LocationDescriptorToFriendlyName(const IR::LocationDescriptor& ir_descriptor) const {
    const A64::LocationDescriptor descriptor{ir_descriptor};
    return fmt::format("a64_{:016X}_fpcr{:08X}",
                       descriptor.PC(),
                       descriptor.FPCR().Value());
}

namespace {
bool EmitTerminalImpl(A64EmitX64& e, IR::Term::ReturnToDispatch, IR::LocationDescriptor, bool) {
    e.code.ReturnFromRunCode();
    return true;
}

// A link to a higher guest PC cannot close a loop on its own: every cycle of blocks contains a
// link to the same or a lower start PC, or an indirect branch, and those check for a halt.
bool IsForwardLink(const A64EmitX64& e, const IR::LocationDescriptor& next, const IR::LocationDescriptor& initial_location) {
    return e.conf.halt_check_on_back_edges && !e.conf.enable_cycle_counting &&
           A64::LocationDescriptor{next}.PC() > A64::LocationDescriptor{initial_location}.PC();
}

void EmitHaltCheckedLink(A64EmitX64& e, const IR::LocationDescriptor& next) {
    e.code.cmp(dword[e.code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, halt_reason))], 0);
    e.AddPatchLocation(next, EmitX64::PatchKind::Jz);
    if (const auto next_bb = e.GetBasicBlock(next)) {
        e.EmitPatchJz(next, next_bb->entrypoint);
    } else {
        e.EmitPatchJz(next);
    }
    e.EmitUnlinkedExit(next);
}

void EmitUncheckedLink(A64EmitX64& e, const IR::LocationDescriptor& next) {
    e.AddPatchLocation(next, EmitX64::PatchKind::Jmp);
    if (auto next_bb = e.GetBasicBlock(next)) {
        e.EmitPatchJmp(next, next_bb->entrypoint);
    } else {
        e.EmitPatchJmp(next);
    }
}

bool EmitTerminalImpl(A64EmitX64& e, IR::Term::LinkBlock terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    // Used for patches and linking
    if (e.conf.HasOptimization(OptimizationFlag::BlockLinking) && !is_single_step) {
        if (IsForwardLink(e, terminal.next, initial_location)) {
            EmitUncheckedLink(e, terminal.next);
            return true;
        }
        if (e.conf.enable_cycle_counting) {
            e.code.cmp(qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, cycles_remaining)], 0);
            e.AddPatchLocation(terminal.next, EmitX64::PatchKind::Jg);
            if (const auto next_bb = e.GetBasicBlock(terminal.next)) {
                e.EmitPatchJg(terminal.next, next_bb->entrypoint);
            } else {
                e.EmitPatchJg(terminal.next);
            }
        } else {
            e.code.cmp(dword[e.code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, halt_reason))], 0);
            e.AddPatchLocation(terminal.next, EmitX64::PatchKind::Jz);
            if (const auto next_bb = e.GetBasicBlock(terminal.next)) {
                e.EmitPatchJz(terminal.next, next_bb->entrypoint);
            } else {
                e.EmitPatchJz(terminal.next);
            }
        }
        e.EmitUnlinkedExit(terminal.next);
    } else {
        EmitMovImm64(e.code, rax, A64::LocationDescriptor{terminal.next}.PC());
        e.code.mov(qword[e.code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, pc))], rax);
        e.code.ReturnFromRunCode();
    }
    return true;
}

bool EmitTerminalImpl(A64EmitX64& e, IR::Term::LinkBlockFast terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    if (e.conf.HasOptimization(OptimizationFlag::BlockLinking) && !is_single_step) {
        if (e.conf.halt_check_on_back_edges && !e.conf.enable_cycle_counting && !IsForwardLink(e, terminal.next, initial_location)) {
            EmitHaltCheckedLink(e, terminal.next);
        } else {
            EmitUncheckedLink(e, terminal.next);
        }
    } else {
        EmitMovImm64(e.code, rax, A64::LocationDescriptor{terminal.next}.PC());
        e.code.mov(qword[e.code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, pc))], rax);
        e.code.ReturnFromRunCode();
    }
    return true;
}

enum class X64Jcc : u8 {
    Jo, Jno, Jc, Jnc, Jz, Jnz, Jbe, Ja, Js, Jns, Jp, Jnp, Jl, Jge, Jle, Jg,
};

constexpr X64Jcc InvertX64Jcc(X64Jcc cc) noexcept {
    return static_cast<X64Jcc>(static_cast<u8>(cc) ^ 1u);
}

void EmitX64JccPtr(BlockOfCode& code, X64Jcc cc, CodePtr target) {
    switch (cc) {
    case X64Jcc::Jo:  code.jo(target); break;
    case X64Jcc::Jno: code.jno(target); break;
    case X64Jcc::Jc:  code.jc(target); break;
    case X64Jcc::Jnc: code.jnc(target); break;
    case X64Jcc::Jz:  code.jz(target); break;
    case X64Jcc::Jnz: code.jnz(target); break;
    case X64Jcc::Jbe: code.jbe(target); break;
    case X64Jcc::Ja:  code.ja(target); break;
    case X64Jcc::Js:  code.js(target); break;
    case X64Jcc::Jns: code.jns(target); break;
    case X64Jcc::Jp:  code.jp(target); break;
    case X64Jcc::Jnp: code.jnp(target); break;
    case X64Jcc::Jl:  code.jl(target); break;
    case X64Jcc::Jge: code.jge(target); break;
    case X64Jcc::Jle: code.jle(target); break;
    case X64Jcc::Jg:  code.jg(target); break;
    }
}

void EmitX64JccLabel(BlockOfCode& code, X64Jcc cc, const Xbyak::Label& label,
                     Xbyak::CodeGenerator::LabelType type = Xbyak::CodeGenerator::T_AUTO) {
    switch (cc) {
    case X64Jcc::Jo:  code.jo(label, type); break;
    case X64Jcc::Jno: code.jno(label, type); break;
    case X64Jcc::Jc:  code.jc(label, type); break;
    case X64Jcc::Jnc: code.jnc(label, type); break;
    case X64Jcc::Jz:  code.jz(label, type); break;
    case X64Jcc::Jnz: code.jnz(label, type); break;
    case X64Jcc::Jbe: code.jbe(label, type); break;
    case X64Jcc::Ja:  code.ja(label, type); break;
    case X64Jcc::Js:  code.js(label, type); break;
    case X64Jcc::Jns: code.jns(label, type); break;
    case X64Jcc::Jp:  code.jp(label, type); break;
    case X64Jcc::Jnp: code.jnp(label, type); break;
    case X64Jcc::Jl:  code.jl(label, type); break;
    case X64Jcc::Jge: code.jge(label, type); break;
    case X64Jcc::Jle: code.jle(label, type); break;
    case X64Jcc::Jg:  code.jg(label, type); break;
    }
}

std::optional<IR::LocationDescriptor> GetForwardLinkTarget(const A64EmitX64& e, const IR::Term::LeafTerminal& leaf, const IR::LocationDescriptor& initial_location) {
    if (const auto* lb = std::get_if<IR::Term::LinkBlock>(&leaf)) {
        if (IsForwardLink(e, lb->next, initial_location)) {
            return lb->next;
        }
    } else if (const auto* lbf = std::get_if<IR::Term::LinkBlockFast>(&leaf)) {
        if (IsForwardLink(e, lbf->next, initial_location)) {
            return lbf->next;
        }
    }
    return std::nullopt;
}

void EmitDirectPatchJcc(A64EmitX64& e, X64Jcc cc, const IR::LocationDescriptor& target) {
    ASSERT(e.conf.compact_block_exits && e.emitting_block);
    e.EnsureExitStub(target);
    e.AddPatchLocation(target, EmitX64::PatchKind::Jz);
    const CodePtr patch_location = e.code.getCurr();
    if (const auto next_bb = e.GetBasicBlock(target)) {
        EmitX64JccPtr(e.code, cc, next_bb->entrypoint);
    } else if (const auto it = e.exit_stubs.find(target.Value()); it != e.exit_stubs.end()) {
        EmitX64JccPtr(e.code, cc, it->second);
    } else {
        EmitX64JccLabel(e.code, cc, *e.PendingExitStub(target), e.code.T_NEAR);
    }
    e.code.EnsurePatchLocationSize(patch_location, 6);
}

bool EmitTerminalImpl(A64EmitX64& e, IR::Term::PopRSBHint, IR::LocationDescriptor initial_location, bool is_single_step) {
    const bool pc_in_rax = e.pc_in_rax_pos != nullptr && e.pc_in_rax_pos == e.code.getCurr();
    if (HostCallReturn(e.conf) && e.conf.HasOptimization(OptimizationFlag::ReturnStackBuffer) && !is_single_step) {
        // Host `ret` when the guest returns to the address the innermost frame's call pushed.
        // With FastDispatch + pc_in_rax, the [r15+pc] store was deferred into
        // terminal_handler_fast_dispatch_hint_rax (or the slow halt path below).
        const bool fast_dispatch = e.conf.HasOptimization(OptimizationFlag::FastDispatch);
        const bool elide_halt = e.conf.halt_check_on_back_edges && !e.conf.enable_cycle_counting;
        if (!elide_halt) {
            if (pc_in_rax && fast_dispatch) {
                Xbyak::Label no_halt;
                e.code.cmp(dword[e.code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, halt_reason))], 0);
                e.code.je(no_halt);
                e.code.mov(qword[e.code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, pc))], rax);
                e.code.jmp(e.code.GetForceReturnFromRunCodeAddress());
                e.code.L(no_halt);
            } else {
                e.code.cmp(dword[e.code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, halt_reason))], 0);
                e.code.jne(e.code.GetForceReturnFromRunCodeAddress());
            }
        }
        if (!pc_in_rax) {
            e.code.mov(rax, qword[e.code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, pc))]);
        }
        const u64 fpcr_bits = A64::LocationDescriptor{initial_location}.SetPC(0).UniqueHash();
        if (fpcr_bits == 0) {
            // TBI-safe: frame tag at [rsp + ABI_SHADOW_SPACE] has bits [56..63] == 0 (pc_mask).
            // Any non-zero TBI bits in rax mismatch cmp and fall through to
            // terminal_handler_fast_dispatch_hint_rax (which stores pc, checks halt, masks pc_mask).
            e.code.cmp(rax, qword[rsp + ABI_SHADOW_SPACE]);
            if (fast_dispatch) {
                e.code.jne(e.terminal_handler_fast_dispatch_hint_rax);
            } else {
                e.code.jne(e.code.GetReturnFromRunCodeAddress());
            }
        } else {
            e.code.mov(rbx, rax);
            e.code.and_(rbx, qword[e.code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, pc_mask))]);
            e.code.or_(rbx, qword[e.code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, fpcr_location_bits))]);
            e.code.cmp(rbx, qword[rsp + ABI_SHADOW_SPACE]);
            if (fast_dispatch) {
                e.code.jne(e.terminal_handler_fast_dispatch_hint_rax);
            } else {
                e.code.jne(e.code.GetReturnFromRunCodeAddress());
            }
        }
        e.code.lea(rsp, ptr[rsp + (HostCallFrameSize - 8)]);
        e.code.ret();
        return true;
    }
    if (e.conf.HasOptimization(OptimizationFlag::ReturnStackBuffer) && !is_single_step) {
        e.code.jmp(e.terminal_handler_pop_rsb_hint);
    } else {
        e.code.ReturnFromRunCode();
    }
    return true;
}

bool EmitTerminalImpl(A64EmitX64& e, IR::Term::FastDispatchHint, IR::LocationDescriptor, bool is_single_step) {
    const bool pc_in_rax = e.pc_in_rax_pos != nullptr && e.pc_in_rax_pos == e.code.getCurr();
    if (!e.conf.HasOptimization(OptimizationFlag::FastDispatch) || is_single_step) {
        e.code.ReturnFromRunCode();
    } else if (pc_in_rax) {
        if (e.emitting_block && !e.block_has_set_fpcr && !e.conf.enable_cycle_counting &&
            e.terminal_handler_fast_dispatch_ic_miss != nullptr) {
            if (auto* const slot = e.AllocInlineCacheSlot()) {
                Xbyak::Label* const miss_label = e.AddPendingIcMiss(slot);
                e.code.cmp(dword[e.code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, halt_reason))], 0);
                e.code.jne(*miss_label, e.code.T_NEAR);
                e.code.cmp(rax, qword[e.code.rip + static_cast<const void*>(&slot->pc)]);
                e.code.jne(*miss_label, e.code.T_NEAR);
                e.code.jmp(ptr[e.code.rip + static_cast<const void*>(&slot->code_ptr)]);
                return true;
            }
        }
        e.code.jmp(e.terminal_handler_fast_dispatch_hint_rax);
    } else {
        e.code.jmp(e.terminal_handler_fast_dispatch_hint);
    }
    return true;
}

bool EmitTerminalImpl(A64EmitX64& e, IR::Term::If terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    switch (terminal.if_) {
    case IR::Cond::AL:
    case IR::Cond::NV:
        e.EmitLeafTerminal(terminal.then_, initial_location, is_single_step);
        return true;
    default:
        break;
    }

    if (e.conf.compact_block_exits && e.conf.HasOptimization(OptimizationFlag::BlockLinking) && !is_single_step) {
        const auto then_fwd = GetForwardLinkTarget(e, terminal.then_, initial_location);
        const auto else_fwd = then_fwd ? std::nullopt : GetForwardLinkTarget(e, terminal.else_, initial_location);
        if (then_fwd || else_fwd) {
            const bool fp_flags_live = e.code.nzcv_fp_live_pos != nullptr && e.code.nzcv_fp_live_pos == e.code.getCurr();
            std::optional<X64Jcc> pass_cc;
            if (fp_flags_live) {
                switch (terminal.if_) {
                case IR::Cond::VS: pass_cc = X64Jcc::Jp; break;
                case IR::Cond::VC: pass_cc = X64Jcc::Jnp; break;
                case IR::Cond::GE: pass_cc = X64Jcc::Jnc; break;
                case IR::Cond::LT: pass_cc = X64Jcc::Jc; break;
                case IR::Cond::GT: pass_cc = X64Jcc::Ja; break;
                case IR::Cond::LE: pass_cc = X64Jcc::Jbe; break;
                default: break;
                }
                if (pass_cc) {
                    e.code.nzcv_fp_live_pos = nullptr;
                }
            } else {
                const bool int_flags_live = e.code.nzcv_live_pos != nullptr && e.code.nzcv_live_pos == e.code.getCurr();
                const bool cf_inv = int_flags_live && e.code.nzcv_live_cf_inverted;
                switch (terminal.if_) {
                case IR::Cond::EQ: pass_cc = X64Jcc::Jz; break;
                case IR::Cond::NE: pass_cc = X64Jcc::Jnz; break;
                case IR::Cond::CS: pass_cc = cf_inv ? X64Jcc::Jnc : X64Jcc::Jc; break;
                case IR::Cond::CC: pass_cc = cf_inv ? X64Jcc::Jc : X64Jcc::Jnc; break;
                case IR::Cond::MI: pass_cc = X64Jcc::Js; break;
                case IR::Cond::PL: pass_cc = X64Jcc::Jns; break;
                case IR::Cond::VS: pass_cc = X64Jcc::Jo; break;
                case IR::Cond::VC: pass_cc = X64Jcc::Jno; break;
                case IR::Cond::HI: pass_cc = X64Jcc::Ja; break;
                case IR::Cond::LS: pass_cc = X64Jcc::Jbe; break;
                case IR::Cond::GE: pass_cc = X64Jcc::Jge; break;
                case IR::Cond::LT: pass_cc = X64Jcc::Jl; break;
                case IR::Cond::GT: pass_cc = X64Jcc::Jg; break;
                case IR::Cond::LE: pass_cc = X64Jcc::Jle; break;
                default: UNREACHABLE();
                }
                if (int_flags_live) {
                    if (!cf_inv && (terminal.if_ == IR::Cond::HI || terminal.if_ == IR::Cond::LS)) {
                        e.code.cmc();
                    }
                    e.code.nzcv_live_pos = nullptr;
                    e.code.nzcv_live_cf_inverted = false;
                } else {
                    DEBUG_ASSERT_MSG(!e.code.nzcv_mem_stale, "dead-NZCV mismatch: If terminal reads an elided NZCV");
                    e.code.mov(eax, dword[e.code.ABI_JIT_PTR + e.code.GetJitStateInfo().offsetof_cpsr_nzcv]);
                    e.code.LoadRequiredFlagsForCondFromRax(terminal.if_);
                }
            }

            if (pass_cc) {
                if (then_fwd) {
                    EmitDirectPatchJcc(e, *pass_cc, *then_fwd);
                    e.EmitLeafTerminal(terminal.else_, initial_location, is_single_step);
                } else {
                    EmitDirectPatchJcc(e, InvertX64Jcc(*pass_cc), *else_fwd);
                    e.EmitLeafTerminal(terminal.then_, initial_location, is_single_step);
                }
                return true;
            }
        }
    }

    Xbyak::Label pass = e.EmitCond(terminal.if_);
    e.EmitLeafTerminal(terminal.else_, initial_location, is_single_step);
    e.code.L(pass);
    e.EmitLeafTerminal(terminal.then_, initial_location, is_single_step);
    return true;
}

bool EmitTerminalImpl(A64EmitX64& e, IR::Term::CheckBit terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    X64Jcc fail_cc = X64Jcc::Jz;
    switch (e.check_bit_fail_cc) {
    case A64EmitX64::CheckBitFailCC::None:
        e.code.cmp(e.CheckBitAddress(), u8(0));
        fail_cc = X64Jcc::Jz;
        break;
    case A64EmitX64::CheckBitFailCC::Jz:
        fail_cc = X64Jcc::Jz;
        break;
    case A64EmitX64::CheckBitFailCC::Jnz:
        fail_cc = X64Jcc::Jnz;
        break;
    case A64EmitX64::CheckBitFailCC::Jnc:
        fail_cc = X64Jcc::Jnc;
        break;
    }
    e.check_bit_fail_cc = A64EmitX64::CheckBitFailCC::None;

    if (e.conf.compact_block_exits && e.conf.HasOptimization(OptimizationFlag::BlockLinking) && !is_single_step) {
        if (const auto else_fwd = GetForwardLinkTarget(e, terminal.else_, initial_location)) {
            EmitDirectPatchJcc(e, fail_cc, *else_fwd);
            e.EmitLeafTerminal(terminal.then_, initial_location, is_single_step);
            return true;
        }
        if (const auto then_fwd = GetForwardLinkTarget(e, terminal.then_, initial_location)) {
            EmitDirectPatchJcc(e, InvertX64Jcc(fail_cc), *then_fwd);
            e.EmitLeafTerminal(terminal.else_, initial_location, is_single_step);
            return true;
        }
    }

    Xbyak::Label fail;
    EmitX64JccLabel(e.code, fail_cc, fail);
    e.EmitLeafTerminal(terminal.then_, initial_location, is_single_step);
    e.code.L(fail);
    e.EmitLeafTerminal(terminal.else_, initial_location, is_single_step);
    return true;
}

bool EmitTerminalImpl(A64EmitX64& e, IR::Term::CheckHalt terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    e.code.cmp(dword[e.code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, halt_reason))], 0);
    e.code.jne(e.code.GetForceReturnFromRunCodeAddress());
    e.EmitLeafTerminal(terminal.else_, initial_location, is_single_step);
    return true;
}

}

bool A64EmitX64::EmitLeafTerminal(IR::Term::LeafTerminal const& terminal, IR::LocationDescriptor initial_location, bool is_single_step) noexcept {
    if (auto const x = std::get_if<IR::Term::ReturnToDispatch>(&terminal))
        return EmitTerminalImpl(*this, *x, initial_location, is_single_step);
    if (auto const x = std::get_if<IR::Term::LinkBlock>(&terminal))
        return EmitTerminalImpl(*this, *x, initial_location, is_single_step);
    if (auto const x = std::get_if<IR::Term::LinkBlockFast>(&terminal))
        return EmitTerminalImpl(*this, *x, initial_location, is_single_step);
    if (auto const x = std::get_if<IR::Term::PopRSBHint>(&terminal))
        return EmitTerminalImpl(*this, *x, initial_location, is_single_step);
    if (auto const x = std::get_if<IR::Term::FastDispatchHint>(&terminal))
        return EmitTerminalImpl(*this, *x, initial_location, is_single_step);
    UNREACHABLE();
}

bool A64EmitX64::EmitTerminal(IR::Term::Terminal const& terminal, IR::LocationDescriptor initial_location, bool is_single_step) noexcept {
    if (auto const x = std::get_if<IR::Term::LeafTerminal>(&terminal))
        return EmitLeafTerminal(*x, initial_location, is_single_step);
    if (auto const x = std::get_if<IR::Term::If>(&terminal))
        return EmitTerminalImpl(*this, *x, initial_location, is_single_step);
    if (auto const x = std::get_if<IR::Term::CheckBit>(&terminal))
        return EmitTerminalImpl(*this, *x, initial_location, is_single_step);
    if (auto const x = std::get_if<IR::Term::CheckHalt>(&terminal))
        return EmitTerminalImpl(*this, *x, initial_location, is_single_step);
    UNREACHABLE();
}

Xbyak::Label* A64EmitX64::PendingExitStub(const IR::LocationDescriptor& target) {
    for (const auto& [value, label] : pending_exit_stubs) {
        if (value == target.Value()) {
            return label;
        }
    }
    Xbyak::Label* const label = &shared_labels.emplace_back();
    pending_exit_stubs.emplace_back(target.Value(), label);
    return label;
}

void A64EmitX64::EnsureExitStub(const IR::LocationDescriptor& target) {
    if (!exit_stubs.contains(target.Value())) {
        PendingExitStub(target);
    }
}

void A64EmitX64::FlushPendingExitStubs() {
    for (const auto& [value, label] : pending_exit_stubs) {
        code.L(*label);
        exit_stubs[value] = code.getCurr<CodePtr>();
        EmitMovImm64(code, rax, A64::LocationDescriptor{IR::LocationDescriptor{value}}.PC());
        code.mov(qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, pc))], rax);
        code.ReturnFromRunCode();
    }
    pending_exit_stubs.clear();
    for (const auto& miss : pending_ic_misses) {
        code.L(*miss.label);
        code.lea(rcx, ptr[code.rip + static_cast<const void*>(&miss.slot->pc)]);
        code.jmp(terminal_handler_fast_dispatch_ic_miss, code.T_NEAR);
    }
    pending_ic_misses.clear();
}

void A64EmitX64::EmitUnlinkedExit(const IR::LocationDescriptor& target) {
    if (conf.compact_block_exits) {
        // The stub returns through the dispatcher, which also returns when a halt is pending.
        if (const auto it = exit_stubs.find(target.Value()); it != exit_stubs.end()) {
            code.jmp(it->second, code.T_NEAR);
        } else {
            ASSERT(emitting_block);
            code.jmp(*PendingExitStub(target), code.T_NEAR);
        }
        return;
    }
    EmitMovImm64(code, rax, A64::LocationDescriptor{target}.PC());
    code.mov(qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, pc))], rax);
    code.ForceReturnFromRunCode();
}

// Compact exits: a 5/6-byte rel32 jump to the target block, or to the target's shared exit stub
// while unlinked. Every site gets its stub at first emission, so Unpatch always finds one.
#define COMPACT_PATCH(JCC, SIZE)                                                                    \
    if (conf.compact_block_exits) {                                                                 \
        if (emitting_block) {                                                                       \
            EnsureExitStub(target_desc);                                                            \
        }                                                                                           \
        if (target_code_ptr) {                                                                      \
            code.JCC(target_code_ptr);                                                              \
        } else if (const auto it = exit_stubs.find(target_desc.Value()); it != exit_stubs.end()) { \
            code.JCC(it->second);                                                                   \
        } else {                                                                                    \
            ASSERT(emitting_block);                                                                 \
            code.JCC(*PendingExitStub(target_desc), code.T_NEAR);                                   \
        }                                                                                           \
        code.EnsurePatchLocationSize(patch_location, SIZE);                                         \
        return;                                                                                     \
    }

void A64EmitX64::EmitPatchJg(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr) {
    const CodePtr patch_location = code.getCurr();
    COMPACT_PATCH(jg, 6)
    if (target_code_ptr) {
        code.jg(target_code_ptr);
    } else {
        EmitMovImm64(code, rax, A64::LocationDescriptor{target_desc}.PC());
        code.mov(qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, pc))], rax);
        code.jg(code.GetReturnFromRunCodeAddress());
    }
    code.EnsurePatchLocationSize(patch_location, 23);
}

void A64EmitX64::EmitPatchJz(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr) {
    const CodePtr patch_location = code.getCurr();
    if (conf.compact_block_exits && !emitting_block) {
        // Preserve any 6-byte near Jcc opcode (0F 8x rel32) emitted by EmitDirectPatchJcc or jz.
        const CodePtr dest = target_code_ptr ? target_code_ptr : exit_stubs.at(target_desc.Value());
        const u8* const loc = static_cast<const u8*>(patch_location);
        ASSERT(loc[0] == 0x0F && (loc[1] & 0xF0) == 0x80);
        const s64 diff = static_cast<const u8*>(dest) - (loc + 6);
        ASSERT(std::in_range<s32>(diff));
        code.SetCodePtr(loc + 2);
        code.dd(static_cast<u32>(static_cast<s32>(diff)));
        code.EnsurePatchLocationSize(patch_location, 6);
        return;
    }
    COMPACT_PATCH(jz, 6)
    if (target_code_ptr) {
        code.jz(target_code_ptr);
    } else {
        EmitMovImm64(code, rax, A64::LocationDescriptor{target_desc}.PC());
        code.mov(qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, pc))], rax);
        code.jz(code.GetReturnFromRunCodeAddress());
    }
    code.EnsurePatchLocationSize(patch_location, 23);
}

void A64EmitX64::EmitPatchJmp(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr) {
    const CodePtr patch_location = code.getCurr();
    COMPACT_PATCH(jmp, 5)
    if (target_code_ptr) {
        code.jmp(target_code_ptr);
    } else {
        EmitMovImm64(code, rax, A64::LocationDescriptor{target_desc}.PC());
        code.mov(qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, pc))], rax);
        code.jmp(code.GetReturnFromRunCodeAddress());
    }
    code.EnsurePatchLocationSize(patch_location, 22);
}

#undef COMPACT_PATCH

void A64EmitX64::EmitPatchMovRcx(CodePtr target_code_ptr) {
    if (!target_code_ptr) {
        target_code_ptr = code.GetReturnFromRunCodeAddress();
    }
    const CodePtr patch_location = code.getCurr();
    code.mov(code.rcx, u64(target_code_ptr));
    code.EnsurePatchLocationSize(patch_location, 10);
}

void A64EmitX64::Unpatch(const IR::LocationDescriptor& location) {
    const CodePtr old_entrypoint = [this, &location]() -> CodePtr {
        if (const auto bb = GetBasicBlock(location)) {
            return bb->entrypoint;
        }
        return nullptr;
    }();
    EmitX64::Unpatch(location);
    if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        code.DisableWriting();
        FastDispatchEntry* const set = &(*fast_dispatch_table_lookup)(location.Value());
        for (size_t way = 0; way < fast_dispatch_set_size; ++way) {
            if (set[way].location_descriptor == location.Value()) {
                set[way] = {};
            }
        }
        code.EnableWriting();
    }
    if (ic_pool != nullptr && ic_pool_used > 0) {
        const void* const fallback = terminal_handler_fast_dispatch_hint_rax;
        const u64 target_pc = A64::LocationDescriptor{location}.PC();
        if (old_entrypoint != nullptr) {
            for (size_t i = 0; i < ic_pool_used; ++i) {
                if (ic_pool[i].code_ptr == old_entrypoint ||
                    (ic_pool[i].pc & A64::LocationDescriptor::pc_mask) == target_pc) {
                    ic_pool[i] = {0xFFFF'FFFF'FFFF'FFFFull, fallback};
                }
            }
        } else {
            for (size_t i = 0; i < ic_pool_used; ++i) {
                ic_pool[i] = {0xFFFF'FFFF'FFFF'FFFFull, fallback};
            }
        }
    }
}

}  // namespace Dynarmic::Backend::X64
