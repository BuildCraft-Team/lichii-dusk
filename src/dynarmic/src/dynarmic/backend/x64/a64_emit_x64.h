// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <map>
#include <optional>
#include <tuple>
#include "common/container/unordered_map.h"
#include "common/container/unordered_set.h"
#include <boost/container/small_vector.hpp>
#include <boost/container/static_vector.hpp>

#include "dynarmic/backend/block_range_information.h"
#include "dynarmic/backend/x64/a64_jitstate.h"
#include "dynarmic/backend/x64/emit_x64.h"
#include "dynarmic/backend/x64/reg_alloc.h"
#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/A64/config.h"
#include "dynarmic/ir/terminal.h"

namespace Dynarmic::Backend::X64 {

/// UserConfig::host_call_return in effect: it needs rsp-free blocks (no %rbp frame, no cycle
/// counter on the stack).
inline bool HostCallReturn(const A64::UserConfig& conf) {
    return conf.host_call_return && conf.omit_block_frame && !conf.enable_cycle_counting;
}

struct A64EmitContext final : public EmitContext {
    A64EmitContext(const A64::UserConfig& conf, RegAlloc& reg_alloc, IR::Block& block, boost::container::stable_vector<Xbyak::Label>& shared_labels);

    A64::LocationDescriptor Location() const;
    bool IsSingleStep() const;
    FP::FPCR FPCR(bool fpcr_controlled = true) const override;

    bool HasOptimization(OptimizationFlag flag) const override {
        return conf.HasOptimization(flag);
    }

    const A64::UserConfig& conf;
};

class A64EmitX64 final : public EmitX64 {
public:
    A64EmitX64(BlockOfCode& code, A64::UserConfig conf, A64::Jit* jit_interface);
    ~A64EmitX64() override;

    /// Emit host machine code for a basic block with intermediate representation `block`.
    /// @note block is modified.
    BlockDescriptor Emit(IR::Block& block) noexcept;

    void ClearCache() override;

    void InvalidateCacheRanges(const boost::icl::interval_set<u64>& ranges);

//protected:
    struct FastDispatchEntry {
        u64 location_descriptor = 0xFFFF'FFFF'FFFF'FFFFull;
        const void* code_ptr = nullptr;
    };
    static_assert(sizeof(FastDispatchEntry) == 0x10);
    static constexpr size_t default_fast_dispatch_table_bits = 20;
    /// Entries per set when conf.fast_dispatch_set_associative (one 64-byte cache line).
    static constexpr size_t fast_dispatch_ways = 4;
    struct alignas(64) FastDispatchCacheLine {
        std::array<FastDispatchEntry, fast_dispatch_ways> entries;
    };
    static_assert(sizeof(FastDispatchCacheLine) == 64 && alignof(FastDispatchCacheLine) == 64);

    /// Per-callsite monomorphic inline cache slot (RW data within ±2 GiB of code for RIP-relative access).
    struct InlineCacheEntry {
        u64 pc = 0xFFFF'FFFF'FFFF'FFFFull;
        const void* code_ptr = nullptr;
    };
    static_assert(sizeof(InlineCacheEntry) == 16);

    const void* FastDispatchTableData() const noexcept {
        return fast_dispatch_table.empty() ? nullptr : static_cast<const void*>(fast_dispatch_table.data());
    }
    void ClearFastDispatchTable();
    CodePtr LookupFastDispatch(u64 location_descriptor) const;
    void InsertFastDispatch(u64 location_descriptor, CodePtr code_ptr);
    void InitInlineCachePool();
    void ClearInlineCachePool();
    InlineCacheEntry* AllocInlineCacheSlot();
    Xbyak::Label* AddPendingIcMiss(InlineCacheEntry* slot);
    void GenMemory128Accessors();
    void GenFastmemFallbacks();
    void GenCntpctFallback();
    void GenTerminalHandlers();

    void (*GetReadFallback(bool ordered, size_t bitsize, int vaddr_idx, int value_idx))();
    void (*GetWriteFallback(bool ordered, size_t bitsize, int vaddr_idx, int value_idx))();
    void (*GetReadFallbackXmm(size_t bitsize, int vaddr_idx, int value_idx))();
    void (*GetWriteFallbackXmm(size_t bitsize, int vaddr_idx, int value_idx))();
    void (*GetExclusiveWriteFallback(bool ordered, size_t bitsize, int vaddr_idx, int value_idx))();
    void (*EmitReadFallbackStub(bool ordered, size_t bitsize, int vaddr_idx, int value_idx))();
    void (*EmitWriteFallbackStub(bool ordered, size_t bitsize, int vaddr_idx, int value_idx))();
    void (*EmitReadFallbackXmmStub(size_t bitsize, int vaddr_idx, int value_idx))();
    void (*EmitWriteFallbackXmmStub(size_t bitsize, int vaddr_idx, int value_idx))();
    void (*EmitExclusiveWriteFallbackStub(bool ordered, size_t bitsize, int vaddr_idx, int value_idx))();

    // Microinstruction emitters
    void EmitPushRSB(EmitContext& ctx, IR::Inst* inst);
#define OPCODE(...)
#define A32OPC(...)
#define A64OPC(name, type, ...) void EmitA64##name(A64EmitContext& ctx, IR::Inst* inst);
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC

    // Helpers
    std::string LocationDescriptorToFriendlyName(const IR::LocationDescriptor&) const override;

    // Fastmem information
    using DoNotFastmemMarker = std::tuple<IR::LocationDescriptor, unsigned>;
    /// Where a fastmem access that faults goes: code addresses are offsets in the code space.
    struct FastmemPatchInfo {
        u32 rip;
        u32 resume_rip;
        u32 callback;
        u32 inst_name : 23;
        u32 fault_count : 8;
        u32 recompile : 1;
        IR::LocationDescriptor location;
    };
    std::optional<DoNotFastmemMarker> ShouldFastmem(A64EmitContext& ctx, IR::Inst* inst) const;
    void AddFastmemPatch(CodePtr location, CodePtr resume_location, void (*callback)(), const DoNotFastmemMarker& marker, bool recompile);
    std::optional<FakeCall> FastmemCallback(u64 rip);

    // Memory access helpers
    enum class AtomicOp : u8 {
        Add,
        Swap,
        Clear,
        Set,
        Eor,
        CompareAndSwap,
    };
    struct CoalescedWriteEntry {
        IR::Inst* inst = nullptr;
        IR::Inst* add_inst = nullptr;
        s32 offset = 0;
        u8 bitsize = 0;
    };
    struct CoalescedWriteBurst {
        IR::Inst* end_inst = nullptr;
        s32 d_min = 0;
        s32 anchor_offset = 0;
        u32 span = 0;
        boost::container::small_vector<CoalescedWriteEntry, 8> writes;
    };
    struct CoalescedReadEntry {
        IR::Inst* inst = nullptr;
        IR::Inst* add_inst = nullptr;
        s32 offset = 0;
        u8 bitsize = 0;
        bool use_xmm = false;
    };
    struct CoalescedReadBurst {
        IR::Inst* end_inst = nullptr;
        s32 d_min = 0;
        s32 anchor_offset = 0;
        u32 span = 0;
        boost::container::small_vector<CoalescedReadEntry, 8> reads;
    };
    void EmitCheckMemoryAbort(A64EmitContext& ctx, IR::Inst* inst, Xbyak::Label* end = nullptr);
    template<std::size_t bitsize, auto callback>
    void EmitMemoryRead(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitMemoryWrite(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveReadMemory(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveWriteMemory(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveReadMemoryInline(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveWriteMemoryInline(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, AtomicOp op>
    void EmitAtomicMemoryOp(A64EmitContext& ctx, IR::Inst* inst);
    void EmitCoalescedWriteBurst(A64EmitContext& ctx, const CoalescedWriteBurst& burst);
    void EmitCoalescedReadBurst(A64EmitContext& ctx, const CoalescedReadBurst& burst);

    // Terminal instruction emitters
    bool EmitLeafTerminal(IR::Term::LeafTerminal const& terminal, IR::LocationDescriptor initial_location, bool is_single_step) noexcept override;
    bool EmitTerminal(IR::Term::Terminal const& terminal, IR::LocationDescriptor initial_location, bool is_single_step) noexcept override;

    // Patching
    void Unpatch(const IR::LocationDescriptor& target_desc) override;
    void EmitPatchJg(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) override;
    void EmitPatchJz(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) override;
    void EmitPatchJmp(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) override;
    void EmitPatchMovRcx(CodePtr target_code_ptr = nullptr) override;

//data
    const A64::UserConfig conf;
    RegAlloc reg_alloc; //reusable reg alloc
    BlockRangeInformation<u64> block_ranges;
    std::vector<FastDispatchCacheLine> fast_dispatch_table;
    /// Byte offset mask of a set (or entry) in fast_dispatch_table.
    u32 fast_dispatch_table_mask = 0;
    size_t fast_dispatch_set_size = 1;
    /// Condition under which CheckBit fails (jumps to else_) using live host flags left by
    /// EmitA64SetCheckBit (None means load CheckBitAddress() and cmp with 0).
    enum class CheckBitFailCC : u8 { None, Jz, Jnz, Jnc };
    CheckBitFailCC check_bit_fail_cc = CheckBitFailCC::None;
    /// Single-use IsZero32/IsZero64/TestBit folded into the block's final A64SetCheckBit.
    const IR::Inst* folded_check_bit_src = nullptr;
    /// True immediately after an inline SVC 0x1E (GetSystemTick) marker so EmitA64GetCNTPCT
    /// emits the lean no-pause path.
    bool svc_0x1e_cntpct_pending = false;
    /// Final EmitA64SetPC left the next guest PC in RAX right before PopRSBHint/FastDispatchHint.
    const void* pc_in_rax_pos = nullptr;
    /// host_call_return: the guest return address of the block's BL/BLR, pushed as a host call
    /// frame right before the terminal.
    std::optional<IR::LocationDescriptor> call_return_target;
    void EmitHostCall(const IR::LocationDescriptor& return_target);
    /// Where the check bit lives: the JIT state with host_call_return, else the stack.
    Xbyak::Address CheckBitAddress() const;

    // Compact block exits (conf.compact_block_exits): one shared unlinked-exit stub per target
    // descriptor, created while a block that links to it is emitted, and kept until ClearCache.
    ::Common::unordered_map<u64, CodePtr> exit_stubs;
    std::vector<std::pair<u64, Xbyak::Label*>> pending_exit_stubs;
    struct PendingIcMiss {
        Xbyak::Label* label;
        InlineCacheEntry* slot;
    };
    std::vector<PendingIcMiss> pending_ic_misses;
    InlineCacheEntry* ic_pool = nullptr;
    size_t ic_pool_capacity = 0;
    size_t ic_pool_used = 0;
    bool block_has_set_fpcr = false;
    bool emitting_block = false;
    Xbyak::Label* PendingExitStub(const IR::LocationDescriptor& target);
    void EnsureExitStub(const IR::LocationDescriptor& target);
    void FlushPendingExitStubs();
    /// Leaves the block for `target` without linking: stores the PC and returns to the dispatcher.
    void EmitUnlinkedExit(const IR::LocationDescriptor& target);
    std::vector<FastmemPatchInfo> fastmem_patch_info;  // sorted by rip
    ::Common::unordered_map<std::tuple<bool, size_t, int, int>, void (*)()> read_fallbacks;
    ::Common::unordered_map<std::tuple<bool, size_t, int, int>, void (*)()> write_fallbacks;
    ::Common::unordered_map<std::tuple<size_t, int, int>, void (*)()> read_fallbacks_xmm;
    ::Common::unordered_map<std::tuple<size_t, int, int>, void (*)()> write_fallbacks_xmm;
    ::Common::unordered_map<std::tuple<bool, size_t, int, int>, void (*)()> exclusive_write_fallbacks;
    ::Common::unordered_set<DoNotFastmemMarker> do_not_fastmem;
    std::vector<CoalescedWriteBurst> write_bursts;
    std::vector<const IR::Inst*> deferred_burst_writes;
    std::vector<CoalescedReadBurst> read_bursts;
    std::vector<const IR::Inst*> deferred_burst_reads;
    boost::container::stable_vector<Xbyak::Label> shared_labels;
    const void* terminal_handler_pop_rsb_hint = nullptr;
    const void* terminal_handler_fast_dispatch_hint = nullptr;
    const void* terminal_handler_fast_dispatch_hint_rax = nullptr;
    const void* terminal_handler_fast_dispatch_hint_rbx = nullptr;
    const void* terminal_handler_fast_dispatch_ic_miss = nullptr;
    const void* cntpct_fallback = nullptr;
    FastDispatchEntry& (*fast_dispatch_table_lookup)(u64) = nullptr;
    A64::Jit* jit_interface = nullptr;
    void (*memory_read_128)() = nullptr;
    void (*memory_write_128)() = nullptr;
    void (*memory_exclusive_write_128)() = nullptr;
};

}  // namespace Dynarmic::Backend::X64
