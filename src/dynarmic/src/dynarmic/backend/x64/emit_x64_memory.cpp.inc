// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#define CONCATENATE_TOKENS(x, y) CONCATENATE_TOKENS_IMPL(x, y)
#define CONCATENATE_TOKENS_IMPL(x, y) x##y

#define AxxEmitX64 CONCATENATE_TOKENS(Axx, EmitX64)
#define AxxEmitContext CONCATENATE_TOKENS(Axx, EmitContext)
#define AxxJitState CONCATENATE_TOKENS(Axx, JitState)
#define AxxUserConfig Axx::UserConfig

namespace {
using Vector = std::array<u64, 2>;
}

std::optional<AxxEmitX64::DoNotFastmemMarker> AxxEmitX64::ShouldFastmem(AxxEmitContext& ctx, IR::Inst* inst) const {
    if (!conf.fastmem_pointer || !exception_handler.SupportsFastmem()) {
        return std::nullopt;
    }

    const auto marker = std::make_tuple(ctx.Location(), inst->GetName());
    if (do_not_fastmem.count(marker) > 0) {
        return std::nullopt;
    }
    return marker;
}

void AxxEmitX64::AddFastmemPatch(CodePtr location, CodePtr resume_location, void (*callback)(), const DoNotFastmemMarker& marker, bool recompile) {
    const u64 base = std::bit_cast<u64>(code.getCode());
    const auto offset = [base](u64 address) {
        ASSERT(address >= base && address - base <= UINT32_MAX);
        return u32(address - base);
    };
    FastmemPatchInfo info{
        .rip = offset(std::bit_cast<u64>(location)),
        .resume_rip = offset(std::bit_cast<u64>(resume_location)),
        .callback = offset(std::bit_cast<u64>(callback)),
        .inst_name = 0,
        .fault_count = 0,
        .recompile = 0,
        .location = std::get<0>(marker),
    };
    info.inst_name = std::get<1>(marker);
    info.recompile = recompile ? 1 : 0;
    // Code is emitted in address order; only a block's deferred fallbacks can come after a later
    // access of the same block.
    auto it = fastmem_patch_info.end();
    if (!fastmem_patch_info.empty() && fastmem_patch_info.back().rip >= info.rip) {
        it = std::lower_bound(fastmem_patch_info.begin(), fastmem_patch_info.end(), info.rip,
                              [](const FastmemPatchInfo& entry, u32 value) { return entry.rip < value; });
        if (it != fastmem_patch_info.end() && it->rip == info.rip) {
            return;
        }
    }
    fastmem_patch_info.insert(it, info);
}

std::optional<FakeCall> AxxEmitX64::FastmemCallback(u64 rip_) {
    const u64 base = std::bit_cast<u64>(code.getCode());
    auto iter = rip_ >= base && rip_ - base <= UINT32_MAX
                    ? std::lower_bound(fastmem_patch_info.begin(), fastmem_patch_info.end(), u32(rip_ - base),
                                       [](const FastmemPatchInfo& entry, u32 value) { return entry.rip < value; })
                    : fastmem_patch_info.end();
    if (iter != fastmem_patch_info.end() && iter->rip == u32(rip_ - base)) {
        static const u32 fastmem_threshold = [] {
            const char* const v = std::getenv("EDEN_NX2_FASTMEM_THRESHOLD");
            if (v == nullptr || v[0] == '\0') {
                return u32{1};
            }
            const long parsed = std::strtol(v, nullptr, 10);
            return parsed > 0 ? static_cast<u32>((std::min<long>)(parsed, 255)) : u32{1};
        }();
        bool do_recompile = false;
        if (iter->recompile) {
            const u32 count = iter->fault_count < 255 ? ++iter->fault_count : 255;
            do_recompile = count >= fastmem_threshold;
        }
        RecordFastmemFault(conf, do_recompile);
        FakeCall result{
            .call_rip = base + iter->callback,
            .ret_rip = base + iter->resume_rip,
        };
        if (do_recompile) {
            const DoNotFastmemMarker marker{iter->location, static_cast<unsigned>(iter->inst_name)};
            do_not_fastmem.insert(marker);
            InvalidateBasicBlocks({std::get<0>(marker)});
        }
        return result;
    }
    return std::nullopt;
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitMemoryRead(AxxEmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool ordered = IsOrdered(args[2].GetImmediateAccType());
    const auto fastmem_marker = ShouldFastmem(ctx, inst);
    const bool can_preserve_flags = [&](const auto& cfg) {
        if constexpr (std::is_same_v<AxxEmitContext, A64EmitContext>) {
            return fastmem_marker.has_value() && !ordered && !cfg.check_halt_on_memory_access &&
                   cfg.fastmem_address_space_bits == 64 && !args[1].IsImmediate();
        }
        return false;
    }(conf);
    const bool flags_live = can_preserve_flags && code.nzcv_live_pos != nullptr && code.nzcv_live_pos == code.getCurr();
    const bool fp_flags_live = can_preserve_flags && code.nzcv_fp_live_pos != nullptr && code.nzcv_fp_live_pos == code.getCurr();
    // The address is base + disp with the Add folded in here (A64 fold_address_offsets).
    std::optional<s32> disp = args[1].IsImmediate() ? std::nullopt : code.FoldedAddressDisp(args[1].GetInst());

    if (!conf.page_table && !fastmem_marker) {
        // Neither fastmem nor page table: Use callbacks
        if constexpr (bitsize == 128) {
            ctx.reg_alloc.HostCall(code, nullptr, {}, args[1]);
            if (ordered) code.mfence();
            code.CallFunction(memory_read_128);
            ctx.reg_alloc.DefineValue(code, inst, xmm1);
        } else {
            ctx.reg_alloc.HostCall(code, inst, {}, args[1]);
            if (disp) {
                code.lea(code.ABI_PARAM2, code.ptr[code.ABI_PARAM2 + FoldedDisp(*disp)]);
            }
            code.mov(code.ABI_PARAM3.cvt32(), bitsize / CHAR_BIT);
            if (ordered) code.mfence();
            Devirtualize<callback>(conf.callbacks).EmitCall(code);
            code.ZeroExtendFrom(bitsize, code.ABI_RETURN);
        }
        EmitCheckMemoryAbort(ctx, inst);
        return;
    }

    if (ordered && bitsize == 128) {
        // Required for atomic 128-bit loads/stores
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RAX);
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RBX);
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RCX);
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RDX);
    }

    constexpr bool can_use_xmm = std::is_same_v<AxxEmitContext, A64EmitContext> && (bitsize == 32 || bitsize == 64);
    const bool use_xmm = [&] {
        if constexpr (can_use_xmm) {
            return !ordered && args[2].GetImmediateAccType() == IR::AccType::VEC;
        }
        return false;
    }();

    Xbyak::Reg64 vaddr = ctx.reg_alloc.UseGpr(code, args[1]);
    const int value_idx = (bitsize == 128 || use_xmm) ? ctx.reg_alloc.ScratchXmm(code).getIdx() : ctx.reg_alloc.ScratchGpr(code).getIdx();
    if (disp && !fastmem_marker) {
        const Xbyak::Reg64 real_vaddr = ctx.reg_alloc.ScratchGpr(code);
        code.lea(real_vaddr, code.ptr[vaddr + FoldedDisp(*disp)]);
        vaddr = real_vaddr;
        disp.reset();
    }

    const auto wrapped_fn = [&](auto* self) {
        if constexpr (can_use_xmm) {
            if (use_xmm) {
                return self->GetReadFallbackXmm(bitsize, vaddr.getIdx(), value_idx);
            }
        }
        return self->GetReadFallback(ordered, bitsize, vaddr.getIdx(), value_idx);
    }(this);

    SharedLabel abort = ctx.GenSharedLabel(), end = ctx.GenSharedLabel();

    if (fastmem_marker) {
        // Use fastmem
        bool require_abort_handling = false;
        auto src_ptr = EmitFastmemVAddr(code, ctx, *abort, vaddr, require_abort_handling);
        if (disp) {
            src_ptr = src_ptr + FoldedDisp(*disp);
        }

        const auto location = [&] {
            if constexpr (can_use_xmm) {
                if (use_xmm) {
                    return EmitReadMemoryMovXmm<bitsize>(code, value_idx, src_ptr);
                }
            }
            return EmitReadMemoryMov<bitsize>(code, value_idx, src_ptr, ordered);
        }();

        if (!disp && !require_abort_handling && !conf.check_halt_on_memory_access) {
            AddFastmemPatch(location, code.getCurr(), wrapped_fn, *fastmem_marker, conf.recompile_on_fastmem_failure);
        } else {
            ColdEmits(code, ctx).emplace_back([=, this, &ctx] {
                if (disp) {
                    // A fault enters `stub`, which adds disp to vaddr and tail-calls the fallback; the
                    // fallback returns to `resume`, which takes disp off again.
                    code.L(*abort);
                    code.lea(vaddr, code.ptr[vaddr + FoldedDisp(*disp)]);
                    code.call(wrapped_fn);
                    const auto resume = code.getCurr();
                    code.lea(vaddr, code.ptr[vaddr + FoldedDisp(-*disp)]);
                    EmitCheckMemoryAbort(ctx, inst, end);
                    code.jmp(*end, code.T_NEAR);
                    const auto stub = code.getCurr<void (*)()>();
                    code.lea(vaddr, code.ptr[vaddr + FoldedDisp(*disp)]);
                    code.jmp(reinterpret_cast<const void*>(wrapped_fn), code.T_NEAR);
                    AddFastmemPatch(location, resume, stub, *fastmem_marker, conf.recompile_on_fastmem_failure);
                    return;
                }
                code.L(*abort);
                code.call(wrapped_fn);

                AddFastmemPatch(location, code.getCurr(), wrapped_fn, *fastmem_marker, conf.recompile_on_fastmem_failure);

                EmitCheckMemoryAbort(ctx, inst, end);
                code.jmp(*end, code.T_NEAR);
            });
        }
    } else {
        // Use page table
        ASSERT(conf.page_table);
        const auto src_ptr = EmitVAddrLookup(code, ctx, bitsize, *abort, vaddr);
        if constexpr (can_use_xmm) {
            if (use_xmm) {
                EmitReadMemoryMovXmm<bitsize>(code, value_idx, src_ptr);
            } else {
                EmitReadMemoryMov<bitsize>(code, value_idx, src_ptr, ordered);
            }
        } else {
            EmitReadMemoryMov<bitsize>(code, value_idx, src_ptr, ordered);
        }

        ColdEmits(code, ctx).emplace_back([=, this, &ctx] {
            code.L(*abort);
            code.call(wrapped_fn);
            EmitCheckMemoryAbort(ctx, inst, end);
            code.jmp(*end, code.T_NEAR);
        });
    }
    code.L(*end);

    if constexpr (bitsize == 128) {
        ctx.reg_alloc.DefineValue(code, inst, Xbyak::Xmm{value_idx});
    } else if (use_xmm) {
        ctx.reg_alloc.DefineValue(code, inst, Xbyak::Xmm{value_idx});
        if constexpr (bitsize == 32) {
            code.MarkUpper96Zero(inst);
        } else if constexpr (bitsize == 64) {
            code.MarkUpper64Zero(inst);
        }
    } else {
        ctx.reg_alloc.DefineValue(code, inst, Xbyak::Reg64{value_idx});
    }
    if (flags_live) {
        code.nzcv_live_pos = code.getCurr();
    }
    if (fp_flags_live) {
        code.nzcv_fp_live_pos = code.getCurr();
    }
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitMemoryWrite(AxxEmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool ordered = IsOrdered(args[3].GetImmediateAccType());
    const auto fastmem_marker = ShouldFastmem(ctx, inst);
    constexpr bool is_a64 = std::is_same_v<AxxEmitContext, A64EmitContext>;
    const bool direct_imm_fastmem = [&](const auto& cfg) {
        if constexpr (is_a64 && bitsize != 128) {
            return fastmem_marker.has_value() && !ordered && !cfg.check_halt_on_memory_access &&
                   cfg.fastmem_address_space_bits == 64 && !args[1].IsImmediate() &&
                   args[2].IsImmediate() && (bitsize < 64 || args[2].FitsInImmediateS32());
        }
        return false;
    }(conf);
    const bool can_preserve_flags = [&](const auto& cfg) {
        if constexpr (is_a64) {
            return fastmem_marker.has_value() && !ordered && !cfg.check_halt_on_memory_access &&
                   cfg.fastmem_address_space_bits == 64 && !args[1].IsImmediate() &&
                   (!args[2].IsImmediate() || direct_imm_fastmem);
        }
        return false;
    }(conf);
    const bool flags_live = can_preserve_flags && code.nzcv_live_pos != nullptr && code.nzcv_live_pos == code.getCurr();
    const bool fp_flags_live = can_preserve_flags && code.nzcv_fp_live_pos != nullptr && code.nzcv_fp_live_pos == code.getCurr();
    std::optional<s32> disp = args[1].IsImmediate() ? std::nullopt : code.FoldedAddressDisp(args[1].GetInst());

    if constexpr (is_a64 && bitsize != 128) {
        if (direct_imm_fastmem) {
            const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseGpr(code, args[1]);
            const int tmp_idx = vaddr.getIdx() == 0 ? 1 : 0;  // RAX or RCX, guaranteed != vaddr
            const auto wrapped_fn = this->GetWriteFallback(false, bitsize, vaddr.getIdx(), tmp_idx);
            const u64 imm_u64 = bitsize == 64 ? args[2].GetImmediateS32() : args[2].GetImmediateU64();

            const auto dest_ptr = disp ? (r13 + vaddr + FoldedDisp(*disp)) : (r13 + vaddr);
            const auto location = code.getCurr();
            if constexpr (bitsize == 8) {
                code.mov(code.byte[dest_ptr], static_cast<u8>(imm_u64));
            } else if constexpr (bitsize == 16) {
                code.mov(word[dest_ptr], static_cast<u16>(imm_u64));
            } else if constexpr (bitsize == 32) {
                code.mov(dword[dest_ptr], static_cast<u32>(imm_u64));
            } else {
                static_assert(bitsize == 64);
                code.mov(qword[dest_ptr], imm_u64);
            }
            const auto resume = code.getCurr();

            ColdEmits(code, ctx).emplace_back([this, vaddr, tmp_idx, imm_u64, disp, wrapped_fn, location, resume, fastmem_marker] {
                const Xbyak::Reg64 tmp{tmp_idx};
                const auto stub = code.getCurr<void (*)()>();
                // Entry from ExceptionHandler: rsp is 8 mod 16 (ret_rip pushed).
                // push/mov/lea/pop preserve RFLAGS; call wrapped_fn enters with rsp = 8 mod 16.
                code.push(tmp);
                if constexpr (bitsize == 8) {
                    code.mov(tmp.cvt32(), static_cast<u32>(imm_u64 & 0xFFu));
                } else if constexpr (bitsize == 16) {
                    code.mov(tmp.cvt32(), static_cast<u32>(imm_u64 & 0xFFFFu));
                } else if constexpr (bitsize == 32) {
                    code.mov(tmp.cvt32(), static_cast<u32>(imm_u64));
                } else {
                    if (imm_u64 <= 0xFFFF'FFFFULL) {
                        code.mov(tmp.cvt32(), static_cast<u32>(imm_u64));
                    } else {
                        code.mov(tmp, imm_u64);
                    }
                }
                if (disp) {
                    code.lea(vaddr, code.ptr[vaddr + FoldedDisp(*disp)]);
                }
                code.call(wrapped_fn);
                if (disp) {
                    code.lea(vaddr, code.ptr[vaddr + FoldedDisp(-*disp)]);
                }
                code.pop(tmp);
                code.ret();
                AddFastmemPatch(location, resume, stub, *fastmem_marker, conf.recompile_on_fastmem_failure);
            });

            if (flags_live) {
                code.nzcv_live_pos = code.getCurr();
            }
            if (fp_flags_live) {
                code.nzcv_fp_live_pos = code.getCurr();
            }
            return;
        }
    }

    if (!conf.page_table && !fastmem_marker) {
        // Neither fastmem nor page table: Use callbacks
        if constexpr (bitsize == 128) {
            ctx.reg_alloc.Use(code, args[1], ABI_PARAM2);
            ctx.reg_alloc.Use(code, args[2], HostLoc::XMM1);
            ctx.reg_alloc.EndOfAllocScope();
            ctx.reg_alloc.HostCall(code, nullptr);
            code.CallFunction(memory_write_128);
        } else {
            // { this, vaddr, value, size }
            ctx.reg_alloc.HostCall(code, nullptr, {}, args[1], args[2]);
            if (disp) {
                code.lea(code.ABI_PARAM2, code.ptr[code.ABI_PARAM2 + FoldedDisp(*disp)]);
            }
            code.mov(code.ABI_PARAM4.cvt32(), bitsize / CHAR_BIT);
            Devirtualize<callback>(conf.callbacks).EmitCall(code);
        }
        if (ordered) code.mfence();
        EmitCheckMemoryAbort(ctx, inst);
        return;
    }

    if (ordered && bitsize == 128) {
        // Required for atomic 128-bit loads/stores
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RAX);
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RBX);
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RCX);
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RDX);
    }

    constexpr bool can_use_xmm = std::is_same_v<AxxEmitContext, A64EmitContext> && (bitsize == 32 || bitsize == 64);
    Xbyak::Reg64 vaddr = ctx.reg_alloc.UseGpr(code, args[1]);
    const bool use_xmm = [&] {
        if constexpr (can_use_xmm) {
            return !ordered && args[2].IsInXmm(ctx.reg_alloc);
        }
        return false;
    }();
    const int value_idx = (bitsize == 128 || use_xmm)
                            ? ctx.reg_alloc.UseXmm(code, args[2]).getIdx()
                            : (ordered ? ctx.reg_alloc.UseScratchGpr(code, args[2]).getIdx() : ctx.reg_alloc.UseGpr(code, args[2]).getIdx());
    // The fault path below adjusts vaddr in place, which needs it apart from the value.
    if (disp && (!fastmem_marker || (bitsize != 128 && !use_xmm && value_idx == vaddr.getIdx()))) {
        const Xbyak::Reg64 real_vaddr = ctx.reg_alloc.ScratchGpr(code);
        code.lea(real_vaddr, code.ptr[vaddr + FoldedDisp(*disp)]);
        vaddr = real_vaddr;
        disp.reset();
    }

    const auto wrapped_fn = [&](auto* self) {
        if constexpr (can_use_xmm) {
            if (use_xmm) {
                return self->GetWriteFallbackXmm(bitsize, vaddr.getIdx(), value_idx);
            }
        }
        return self->GetWriteFallback(ordered, bitsize, vaddr.getIdx(), value_idx);
    }(this);

    SharedLabel abort = ctx.GenSharedLabel(), end = ctx.GenSharedLabel();

    if (fastmem_marker) {
        // Use fastmem
        bool require_abort_handling = false;
        auto dest_ptr = EmitFastmemVAddr(code, ctx, *abort, vaddr, require_abort_handling);
        if (disp) {
            dest_ptr = dest_ptr + FoldedDisp(*disp);
        }

        const auto location = [&] {
            if constexpr (can_use_xmm) {
                if (use_xmm) {
                    return EmitWriteMemoryMovXmm<bitsize>(code, dest_ptr, value_idx);
                }
            }
            return EmitWriteMemoryMov<bitsize>(code, dest_ptr, value_idx, ordered);
        }();

        if (!disp && !require_abort_handling && !conf.check_halt_on_memory_access) {
            AddFastmemPatch(location, code.getCurr(), wrapped_fn, *fastmem_marker, conf.recompile_on_fastmem_failure);
        } else {
            ColdEmits(code, ctx).emplace_back([=, this, &ctx] {
                if (disp) {
                    // A fault enters `stub`, which adds disp to vaddr and tail-calls the fallback; the
                    // fallback returns to `resume`, which takes disp off again.
                    code.L(*abort);
                    code.lea(vaddr, code.ptr[vaddr + FoldedDisp(*disp)]);
                    code.call(wrapped_fn);
                    const auto resume = code.getCurr();
                    code.lea(vaddr, code.ptr[vaddr + FoldedDisp(-*disp)]);
                    EmitCheckMemoryAbort(ctx, inst, end);
                    code.jmp(*end, code.T_NEAR);
                    const auto stub = code.getCurr<void (*)()>();
                    code.lea(vaddr, code.ptr[vaddr + FoldedDisp(*disp)]);
                    code.jmp(reinterpret_cast<const void*>(wrapped_fn), code.T_NEAR);
                    AddFastmemPatch(location, resume, stub, *fastmem_marker, conf.recompile_on_fastmem_failure);
                    return;
                }
                code.L(*abort);
                code.call(wrapped_fn);

                AddFastmemPatch(location, code.getCurr(), wrapped_fn, *fastmem_marker, conf.recompile_on_fastmem_failure);

                EmitCheckMemoryAbort(ctx, inst, end);
                code.jmp(*end, code.T_NEAR);
            });
        }
    } else {
        // Use page table
        ASSERT(conf.page_table);
        const auto dest_ptr = EmitVAddrLookup(code, ctx, bitsize, *abort, vaddr);
        if constexpr (can_use_xmm) {
            if (use_xmm) {
                EmitWriteMemoryMovXmm<bitsize>(code, dest_ptr, value_idx);
            } else {
                EmitWriteMemoryMov<bitsize>(code, dest_ptr, value_idx, ordered);
            }
        } else {
            EmitWriteMemoryMov<bitsize>(code, dest_ptr, value_idx, ordered);
        }

        ColdEmits(code, ctx).emplace_back([=, this, &ctx] {
            code.L(*abort);
            code.call(wrapped_fn);
            EmitCheckMemoryAbort(ctx, inst, end);
            code.jmp(*end, code.T_NEAR);
        });
    }
    code.L(*end);
    if (flags_live) {
        code.nzcv_live_pos = code.getCurr();
    }
    if (fp_flags_live) {
        code.nzcv_fp_live_pos = code.getCurr();
    }
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitExclusiveReadMemory(AxxEmitContext& ctx, IR::Inst* inst) {
    ASSERT(conf.global_monitor != nullptr);
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool ordered = IsOrdered(args[2].GetImmediateAccType());

    if constexpr (bitsize != 128) {
        using T = mcl::unsigned_integer_of_size<bitsize>;

        ctx.reg_alloc.HostCall(code, inst, {}, args[1]);

        code.mov(code.byte[code.ABI_JIT_PTR + AxxJitState::JitOff(offsetof(AxxJitState, exclusive_state))], u8(1));
        code.mov(code.ABI_PARAM1, reinterpret_cast<u64>(&conf));
        if (ordered) {
            code.mfence();
        }
        code.CallLambda([](AxxUserConfig& conf, Axx::VAddr vaddr) -> T {
            return conf.global_monitor->ReadAndMark<T>(conf.processor_id, vaddr, [&]() -> T {
                return (conf.callbacks->*callback)(vaddr, bitsize / CHAR_BIT);
            });
        });
        code.ZeroExtendFrom(bitsize, code.ABI_RETURN);
    } else {
        const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm(code);
        ctx.reg_alloc.Use(code, args[1], ABI_PARAM2);
        ctx.reg_alloc.EndOfAllocScope();
        ctx.reg_alloc.HostCall(code, nullptr);

        code.mov(code.byte[code.ABI_JIT_PTR + AxxJitState::JitOff(offsetof(AxxJitState, exclusive_state))], u8(1));
        code.mov(code.ABI_PARAM1, reinterpret_cast<u64>(&conf));
        ctx.reg_alloc.AllocStackSpace(code, 16 + ABI_SHADOW_SPACE);
        code.lea(code.ABI_PARAM3, ptr[rsp + ABI_SHADOW_SPACE]);
        if (ordered) {
            code.mfence();
        }
        code.CallLambda([](AxxUserConfig& conf, Axx::VAddr vaddr, Vector& ret) {
            ret = conf.global_monitor->ReadAndMark<Vector>(conf.processor_id, vaddr, [&]() -> Vector {
                return (conf.callbacks->*callback)(vaddr);
            });
        });
        code.movups(result, xword[rsp + ABI_SHADOW_SPACE]);
        ctx.reg_alloc.ReleaseStackSpace(code, 16 + ABI_SHADOW_SPACE);

        ctx.reg_alloc.DefineValue(code, inst, result);
    }

    EmitCheckMemoryAbort(ctx, inst);
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitExclusiveWriteMemory(AxxEmitContext& ctx, IR::Inst* inst) {
    ASSERT(conf.global_monitor != nullptr);
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool ordered = IsOrdered(args[3].GetImmediateAccType());

    if constexpr (bitsize == 128) {
        ctx.reg_alloc.Use(code, args[1], ABI_PARAM2);
        ctx.reg_alloc.Use(code, args[2], HostLoc::XMM1);
        ctx.reg_alloc.EndOfAllocScope();
        ctx.reg_alloc.HostCall(code, inst);
    } else {
        ctx.reg_alloc.HostCall(code, inst, {}, args[1], args[2]);
    }

    const Xbyak::Reg64 tmp = ctx.reg_alloc.ScratchGpr(code);
    Xbyak::Label end;
    code.mov(code.ABI_RETURN, u32(1));
    code.movzx(tmp.cvt32(), code.byte[code.ABI_JIT_PTR + AxxJitState::JitOff(offsetof(AxxJitState, exclusive_state))]);
    code.test(tmp.cvt8(), tmp.cvt8());
    code.je(end);
    code.xor_(tmp.cvt32(), tmp.cvt32());
    code.xchg(tmp.cvt8(), code.byte[code.ABI_JIT_PTR + AxxJitState::JitOff(offsetof(AxxJitState, exclusive_state))]);
    code.mov(code.ABI_PARAM1, u64(&conf));
    if constexpr (bitsize != 128) {
        using T = mcl::unsigned_integer_of_size<bitsize>;
        code.CallLambda([](AxxUserConfig& conf, Axx::VAddr vaddr, T value) -> u32 {
            return conf.global_monitor->DoExclusiveOperation<T>(conf.processor_id, vaddr, [&](T expected) -> bool {
                return (conf.callbacks->*callback)(vaddr, value, expected);
            }) ? 0 : 1;
        });
        if (ordered) {
            code.mfence();
        }
    } else {
        ctx.reg_alloc.AllocStackSpace(code, 16 + ABI_SHADOW_SPACE);
        code.lea(code.ABI_PARAM3, ptr[rsp + ABI_SHADOW_SPACE]);
        code.movaps(xword[code.ABI_PARAM3], xmm1);
        code.CallLambda([](AxxUserConfig& conf, Axx::VAddr vaddr, Vector& value) -> u32 {
            return conf.global_monitor->DoExclusiveOperation<Vector>(conf.processor_id, vaddr, [&](Vector expected) -> bool {
                return (conf.callbacks->*callback)(vaddr, value, expected);
            }) ? 0 : 1;
        });
        if (ordered) {
            code.mfence();
        }
        ctx.reg_alloc.ReleaseStackSpace(code, 16 + ABI_SHADOW_SPACE);
    }
    code.L(end);

    EmitCheckMemoryAbort(ctx, inst);
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitExclusiveReadMemoryInline(AxxEmitContext& ctx, IR::Inst* inst) {
    ASSERT(conf.global_monitor && conf.fastmem_pointer);
    if (!exception_handler.SupportsFastmem()) {
        EmitExclusiveReadMemory<bitsize, callback>(ctx, inst);
        return;
    }

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    constexpr bool ordered = true;

    if constexpr (ordered && bitsize == 128) {
        // Required for atomic 128-bit loads/stores
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RAX);
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RBX);
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RCX);
        ctx.reg_alloc.ScratchGpr(code, HostLoc::RDX);
    }

    const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseGpr(code, args[1]);
    const int value_idx = bitsize == 128 ? ctx.reg_alloc.ScratchXmm(code).getIdx() : ctx.reg_alloc.ScratchGpr(code).getIdx();
    const auto wrapped_fn = GetReadFallback(ordered, bitsize, vaddr.getIdx(), value_idx);

    const bool inline_local_monitor = [&] {
        if constexpr (std::is_same_v<AxxEmitContext, A64EmitContext>) {
            return conf.HasOptimization(OptimizationFlag::Unsafe_IgnoreGlobalMonitor);
        }
        return false;
    }();

    if constexpr (std::is_same_v<AxxEmitContext, A64EmitContext>) {
        if (inline_local_monitor) {
            code.mov(code.byte[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, exclusive_state))], u8(1));
            code.mov(qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, exclusive_address))], vaddr);

            const auto fastmem_marker = ShouldFastmem(ctx, inst);
            if (fastmem_marker) {
                SharedLabel abort = ctx.GenSharedLabel(), end = ctx.GenSharedLabel();
                bool require_abort_handling = false;

                const auto src_ptr = EmitFastmemVAddr(code, ctx, *abort, vaddr, require_abort_handling);

                const auto location = EmitReadMemoryMov<bitsize>(code, value_idx, src_ptr, ordered);

                AddFastmemPatch(location, code.getCurr(), wrapped_fn, *fastmem_marker, conf.recompile_on_exclusive_fastmem_failure);

                code.L(*end);

                if (require_abort_handling) {
                    ColdEmits(code, ctx).emplace_back([=, this] {
                        code.L(*abort);
                        code.call(wrapped_fn);
                        code.jmp(*end, code.T_NEAR);
                    });
                }
            } else {
                code.call(wrapped_fn);
            }

            EmitWriteMemoryMov<bitsize>(code, code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, exclusive_value)), value_idx, false);

            if constexpr (bitsize == 128) {
                ctx.reg_alloc.DefineValue(code, inst, Xbyak::Xmm{value_idx});
            } else {
                ctx.reg_alloc.DefineValue(code, inst, Xbyak::Reg64{value_idx});
            }

            EmitCheckMemoryAbort(ctx, inst);
            return;
        }
    }

    const Xbyak::Reg64 tmp = ctx.reg_alloc.ScratchGpr(code);
    const Xbyak::Reg64 tmp2 = ctx.reg_alloc.ScratchGpr(code);

    EmitExclusiveLock(code, conf, tmp, tmp2.cvt32());

    code.mov(code.byte[code.ABI_JIT_PTR + AxxJitState::JitOff(offsetof(AxxJitState, exclusive_state))], u8(1));
    code.mov(tmp, std::bit_cast<u64>(GetExclusiveMonitorAddressPointer(conf.global_monitor, conf.processor_id)));
    code.mov(qword[tmp], vaddr);

    const auto fastmem_marker = ShouldFastmem(ctx, inst);
    if (fastmem_marker) {
        SharedLabel abort = ctx.GenSharedLabel(), end = ctx.GenSharedLabel();
        bool require_abort_handling = false;

        const auto src_ptr = EmitFastmemVAddr(code, ctx, *abort, vaddr, require_abort_handling);

        const auto location = EmitReadMemoryMov<bitsize>(code, value_idx, src_ptr, ordered);

        AddFastmemPatch(location, code.getCurr(), wrapped_fn, *fastmem_marker, conf.recompile_on_exclusive_fastmem_failure);

        code.L(*end);

        if (require_abort_handling) {
            ColdEmits(code, ctx).emplace_back([=, this] {
                code.L(*abort);
                code.call(wrapped_fn);
                code.jmp(*end, code.T_NEAR);
            });
        }
    } else {
        code.call(wrapped_fn);
    }

    code.mov(tmp, std::bit_cast<u64>(GetExclusiveMonitorValuePointer(conf.global_monitor, conf.processor_id)));
    EmitWriteMemoryMov<bitsize>(code, tmp, value_idx, false);

    EmitExclusiveUnlock(code, conf, tmp, tmp2.cvt32());

    if constexpr (bitsize == 128) {
        ctx.reg_alloc.DefineValue(code, inst, Xbyak::Xmm{value_idx});
    } else {
        ctx.reg_alloc.DefineValue(code, inst, Xbyak::Reg64{value_idx});
    }

    EmitCheckMemoryAbort(ctx, inst);
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitExclusiveWriteMemoryInline(AxxEmitContext& ctx, IR::Inst* inst) {
    ASSERT(conf.global_monitor && conf.fastmem_pointer);
    if (!exception_handler.SupportsFastmem()) {
        EmitExclusiveWriteMemory<bitsize, callback>(ctx, inst);
        return;
    }

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    constexpr bool ordered = true;

    const auto value = [&] {
        if constexpr (bitsize == 128) {
            ctx.reg_alloc.ScratchGpr(code, HostLoc::RAX);
            ctx.reg_alloc.ScratchGpr(code, HostLoc::RBX);
            ctx.reg_alloc.ScratchGpr(code, HostLoc::RCX);
            ctx.reg_alloc.ScratchGpr(code, HostLoc::RDX);
            return ctx.reg_alloc.UseXmm(code, args[2]);
        } else {
            ctx.reg_alloc.ScratchGpr(code, HostLoc::RAX);
            return ctx.reg_alloc.UseGpr(code, args[2]);
        }
    }();
    const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseGpr(code, args[1]);
    const Xbyak::Reg32 status = ctx.reg_alloc.ScratchGpr(code).cvt32();
    const auto wrapped_fn = GetExclusiveWriteFallback(ordered, bitsize, vaddr.getIdx(), value.getIdx());

    if constexpr (std::is_same_v<AxxEmitContext, A64EmitContext>) {
        if (conf.HasOptimization(OptimizationFlag::Unsafe_IgnoreGlobalMonitor)) {
            SharedLabel end = ctx.GenSharedLabel();

            code.mov(status, u32(1));
            code.cmp(code.byte[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, exclusive_state))], u8(0));
            code.je(*end, code.T_NEAR);
            code.cmp(qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, exclusive_address))], vaddr);
            code.jne(*end, code.T_NEAR);

            code.mov(code.byte[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, exclusive_state))], u8(0));

            if constexpr (bitsize == 128) {
                code.mov(rax, qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, exclusive_value) + 0)]);
                code.mov(rdx, qword[code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, exclusive_value) + 8)]);
                if (code.HasHostFeature(HostFeature::SSE41)) {
                    code.movq(rbx, value);
                    code.pextrq(rcx, value, 1);
                } else {
                    code.movaps(xmm0, value);
                    code.movq(rbx, xmm0);
                    code.punpckhqdq(xmm0, xmm0);
                    code.movq(rcx, xmm0);
                }
            } else {
                EmitReadMemoryMov<bitsize>(code, rax.getIdx(), code.ABI_JIT_PTR + A64JitState::JitOff(offsetof(A64JitState, exclusive_value)), false);
            }

            const auto fastmem_marker = ShouldFastmem(ctx, inst);
            if (fastmem_marker) {
                SharedLabel abort = ctx.GenSharedLabel();
                bool require_abort_handling = false;

                const auto dest_ptr = EmitFastmemVAddr(code, ctx, *abort, vaddr, require_abort_handling);

                const auto location = code.getCurr();

                switch (bitsize) {
                case 8:
                    code.lock();
                    code.cmpxchg(code.byte[dest_ptr], value.cvt8());
                    break;
                case 16:
                    code.lock();
                    code.cmpxchg(word[dest_ptr], value.cvt16());
                    break;
                case 32:
                    code.lock();
                    code.cmpxchg(dword[dest_ptr], value.cvt32());
                    break;
                case 64:
                    code.lock();
                    code.cmpxchg(qword[dest_ptr], value.cvt64());
                    break;
                case 128:
                    code.lock();
                    code.cmpxchg16b(ptr[dest_ptr]);
                    break;
                default:
                    UNREACHABLE();
                }

                code.setnz(status.cvt8());
                ColdEmits(code, ctx).emplace_back([=, this] {
                    code.L(*abort);
                    code.call(wrapped_fn);

                    AddFastmemPatch(location, code.getCurr(), wrapped_fn, *fastmem_marker, conf.recompile_on_exclusive_fastmem_failure);

                    code.xor_(status.cvt32(), status.cvt32()); //dep-break
                    code.test(code.al, code.al);
                    code.setz(status.cvt8());
                    code.jmp(*end, code.T_NEAR);
                });
            } else {
                code.call(wrapped_fn);
                code.xor_(status.cvt32(), status.cvt32()); //dep-break
                code.test(code.al, code.al);
                code.setz(status.cvt8());
            }

            code.L(*end);
            ctx.reg_alloc.DefineValue(code, inst, status);
            EmitCheckMemoryAbort(ctx, inst);
            return;
        }
    }

    const Xbyak::Reg64 tmp = ctx.reg_alloc.ScratchGpr(code);
    const Xbyak::Reg64 tmp2 = ctx.reg_alloc.ScratchGpr(code);

    EmitExclusiveLock(code, conf, tmp, tmp2.cvt32());

    SharedLabel end = ctx.GenSharedLabel();

    code.mov(status, u32(1));
    code.movzx(tmp.cvt32(), code.byte[code.ABI_JIT_PTR + AxxJitState::JitOff(offsetof(AxxJitState, exclusive_state))]);
    code.test(tmp.cvt8(), tmp.cvt8());
    code.je(*end, code.T_NEAR);
    code.mov(tmp, std::bit_cast<u64>(GetExclusiveMonitorAddressPointer(conf.global_monitor, conf.processor_id)));
    code.cmp(qword[tmp], vaddr);
    code.jne(*end, code.T_NEAR);

    EmitExclusiveTestAndClear(code, conf, vaddr, tmp, rax);

    code.mov(code.byte[code.ABI_JIT_PTR + AxxJitState::JitOff(offsetof(AxxJitState, exclusive_state))], u8(0));
    code.mov(tmp, std::bit_cast<u64>(GetExclusiveMonitorValuePointer(conf.global_monitor, conf.processor_id)));

    if constexpr (bitsize == 128) {
        code.mov(rax, qword[tmp + 0]);
        code.mov(rdx, qword[tmp + 8]);
        if (code.HasHostFeature(HostFeature::SSE41)) {
            code.movq(rbx, value);
            code.pextrq(rcx, value, 1);
        } else {
            code.movaps(xmm0, value);
            code.movq(rbx, xmm0);
            code.punpckhqdq(xmm0, xmm0);
            code.movq(rcx, xmm0);
        }
    } else {
        EmitReadMemoryMov<bitsize>(code, rax.getIdx(), tmp, false);
    }

    const auto fastmem_marker = ShouldFastmem(ctx, inst);
    if (fastmem_marker) {
        SharedLabel abort = ctx.GenSharedLabel();
        bool require_abort_handling = false;

        const auto dest_ptr = EmitFastmemVAddr(code, ctx, *abort, vaddr, require_abort_handling, tmp);

        const auto location = code.getCurr();

        switch (bitsize) {
        case 8:
            code.lock();
            code.cmpxchg(code.byte[dest_ptr], value.cvt8());
            break;
        case 16:
            code.lock();
            code.cmpxchg(word[dest_ptr], value.cvt16());
            break;
        case 32:
            code.lock();
            code.cmpxchg(dword[dest_ptr], value.cvt32());
            break;
        case 64:
            code.lock();
            code.cmpxchg(qword[dest_ptr], value.cvt64());
            break;
        case 128:
            code.lock();
            code.cmpxchg16b(ptr[dest_ptr]);
            break;
        default:
            UNREACHABLE();
        }

        code.setnz(status.cvt8());
        ColdEmits(code, ctx).emplace_back([=, this] {
            code.L(*abort);
            code.call(wrapped_fn);

            AddFastmemPatch(location, code.getCurr(), wrapped_fn, *fastmem_marker, conf.recompile_on_exclusive_fastmem_failure);

            code.xor_(status.cvt32(), status.cvt32()); //dep-break
            code.test(code.al, code.al);
            code.setz(status.cvt8());
            code.jmp(*end, code.T_NEAR);
        });
    } else {
        code.call(wrapped_fn);
        code.xor_(status.cvt32(), status.cvt32()); //dep-break
        code.test(code.al, code.al);
        code.setz(status.cvt8());
    }

    code.L(*end);
    EmitExclusiveUnlock(code, conf, tmp, eax);
    ctx.reg_alloc.DefineValue(code, inst, status);
    EmitCheckMemoryAbort(ctx, inst);
}

#undef AxxEmitX64
#undef AxxEmitContext
#undef AxxJitState
#undef AxxUserConfig
