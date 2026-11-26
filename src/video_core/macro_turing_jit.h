// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

// Eden's Xbyak configuration (its hash maps): every translation unit must see the same one.
#include "common/x64/xbyak.h"

#include "video_core/macro_turing.h"

namespace Tegra {

// x86-64 code for the TU104/GA10x MME: every instruction of the uploaded macro memory compiled
// once (each a block that falls through to the next one, branches and loops through a jump
// table), with the semantics of TuringMacroInterpreter::Execute. Title 1 calls macros ~1.3
// million times a second; the interpreter and the macro memo's lookups were ~10% of its GPU
// thread. Emits (method writes) and register reads call back into C++.
class TuringMacroJit {
public:
    using Word = std::uint32_t;
    using Result = TuringMacroInterpreter::Result;

    struct FastSkipContext {
        Word* regs{};
        Word* shadow{};
        const std::uint8_t* non_exec{};
        std::uint64_t* state_writes{};
        Word* state_count{};
        std::uint64_t* state_flags{};
        std::uint8_t* state_small_flags{};
        const Word* method_meta{};
        Word* state_break{};
        std::uint8_t* state_breaks{};
        bool* state_anywhere{};
        Word state_max_writes{};
        Word fast_draw_param_mask{};
        Word* cb_words{};
        std::uint8_t* cb_offsets{};
        Word* cb_count{};
        std::uint8_t* cb_mode{};
        std::uint8_t* cb_first_off{};
        Word cb_max_words{};
        std::uint64_t* cb_start_gpu_addr{};
        Word* cb_page_bytes_left{};
        bool* cb_draw_pending{};
        void* cb_binds{};
        Word* cb_bind_count{};
        Word cb_bind_max{};
        void* cb_bound{};
        Word* upload_words{};
        Word* upload_count{};
        Word upload_max{};
    };

    struct State {
        std::array<Word, 24> regs;
        Word carry;
        Word method;
        Word increment;
        Word loop_count;
        Word loop_start;
        Word loop_end;
        Word next_pc;
        Word steps;
        Word start;
        Word consumed;
        Word params_size;
        Word fail_pc;
        Word last_pc;
        std::uint8_t end_next;
        std::uint8_t stopped;
        std::uint8_t cancel_end;
        std::uint8_t pad;
        Word scratch_x;
        Word scratch_y;
        const Word* params;
        Word* dram;
        void* user;
        void* fast_user;
        bool (*emit)(State*, Word method, Word value);
        Word (*read)(State*, Word address);
        bool (*start_cb_words)(State*, Word offset, Word value);
        void (*flush_cb_for_state)(State*);
        const std::vector<Word>* fifo;
        const FastSkipContext* fast_ctx;
        Word* fast_regs;
        std::uint64_t* fast_state_writes;
        void* fast_cb_binds;
        Word* fast_cb_words;
        Word* fast_upload_words;
        std::uint8_t fast_draw_pending;
        std::uint8_t fast_cb_bind_eligible;
        std::uint8_t fast_instance_loop;
    };

    struct FastDynamicState {
        const FastSkipContext* ctx{};
        Word* regs{};
        std::uint64_t* state_writes{};
        void* cb_binds{};
        Word* cb_words{};
        Word* upload_words{};
        void* fast_user{};
        bool (*start_cb_words)(State*, Word offset, Word value){};
        void (*flush_cb_for_state)(State*){};
        std::uint8_t draw_pending{};
        std::uint8_t cb_bind_eligible{};
        std::uint8_t instance_loop{};
    };

    struct Program;

    enum Error : Word {
        None = 0,
        FifoUnderflow,
        InvalidSource,
        InvalidDestination,
        UnsupportedExtended,
        InvalidMerge,
        InvalidLoop,
        DataRamReadOutOfBounds,
        DataRamWriteOutOfBounds,
        InvalidOutput,
        UnsupportedEmit,
        OutsideCode,
        StepLimit,
    };

    static std::string_view ErrorText(Word error) {
        constexpr std::array<std::string_view, 13> texts{
            "",
            "parameter FIFO underflow",
            "invalid source register",
            "invalid destination register",
            "unsupported extended operation",
            "invalid merge destination",
            "invalid loop",
            "data RAM read out of bounds",
            "data RAM write out of bounds",
            "invalid output selector",
            "unsupported emitted method",
            "instruction outside uploaded RAM",
            "instruction limit exceeded",
        };
        return error < texts.size() ? texts[error] : "unknown";
    }

    /// Compiles `code` (3 words per instruction) when it differs from what was compiled.
    void Prepare(std::span<const Word> code, std::uint64_t generation, bool trace_pc = false) {
        (void)PrepareAndGet(code, generation, trace_pc);
    }

    [[nodiscard]] const Program* PrepareAndGet(std::span<const Word> code, std::uint64_t generation,
                                               bool trace_pc = false) {
        auto& [program, compiled_generation] = programs[trace_pc];
        if (program && generation == compiled_generation) {
            return program.get();
        }
        program = std::make_unique<Program>(code, trace_pc);
        compiled_generation = generation;
        return program.get();
    }

    template <typename Read, typename Emit>
    Result Execute(Word start, std::vector<Word>& parameters, std::span<Word> data_ram, Read read,
                   Emit emit, Word* last_pc = nullptr) {
        return ExecutePrepared(*programs[last_pc != nullptr].program, start,
                               std::span<const Word>{parameters}, &parameters, data_ram,
                               FastDynamicState{}, read,
                               [&emit](Word method, Word value, State&) {
                                   return emit(method, value);
                               },
                               last_pc);
    }

    template <typename Read, typename EmitWithState>
    Result ExecutePrepared(const Program& program, Word start, std::span<const Word> initial_params,
                           const std::vector<Word>* fifo, std::span<Word> data_ram,
                           const FastDynamicState& fast_dyn, Read read, EmitWithState emit,
                           Word* last_pc = nullptr) {
        State state;
        if (program.zero_regs_count != 0) {
            std::memset(state.regs.data(), 0, size_t{program.zero_regs_count} * sizeof(Word));
        }
        state.carry = state.method = state.increment = 0;
        state.loop_count = state.loop_start = state.loop_end = 0;
        state.consumed = 0;
        state.fail_pc = 0;
        if (last_pc != nullptr) {
            state.last_pc = ~0U;
        }
        state.end_next = state.stopped = state.cancel_end = 0;
        state.start = start;
        state.steps = 1000000;
        state.params = initial_params.data();
        state.params_size = static_cast<Word>(initial_params.size());
        state.dram = data_ram.data();
        state.fifo = fifo;
        state.fast_ctx = fast_dyn.ctx;
        state.fast_regs = fast_dyn.regs;
        state.fast_state_writes = fast_dyn.state_writes;
        state.fast_cb_binds = fast_dyn.cb_binds;
        state.fast_cb_words = fast_dyn.cb_words;
        state.fast_upload_words = fast_dyn.upload_words;
        state.fast_user = fast_dyn.fast_user;
        state.start_cb_words = fast_dyn.start_cb_words;
        state.flush_cb_for_state = fast_dyn.flush_cb_for_state;
        state.fast_draw_pending = fast_dyn.draw_pending;
        state.fast_cb_bind_eligible = fast_dyn.cb_bind_eligible;
        state.fast_instance_loop = fast_dyn.instance_loop;
        Thunks<Read, EmitWithState> thunks{read, emit};
        state.user = &thunks;
        state.emit = &Thunks<Read, EmitWithState>::CallEmit;
        state.read = &Thunks<Read, EmitWithState>::CallRead;
        const Word error = program.entry(&state);
        if (last_pc != nullptr) {
            *last_pc = state.last_pc;
        }
        if (error == None) {
            return {true, state.fail_pc, state.consumed, {}};
        }
        return {false, state.fail_pc, state.consumed, ErrorText(error)};
    }

private:
    template <typename Read, typename Emit>
    struct Thunks {
        Read& read;
        Emit& emit;
        static bool CallEmit(State* state, Word method, Word value) {
            const bool ok = static_cast<Thunks*>(state->user)->emit(method, value, *state);
            // Only MME_DMA_READ_FIFOED (0x158) appends to the FIFO from inside the emit.
            if (method == 0x158 && state->fifo != nullptr) [[unlikely]] {
                state->params = state->fifo->data();
                state->params_size = static_cast<Word>(state->fifo->size());
            }
            return ok;
        }
        static Word CallRead(State* state, Word address) {
            return static_cast<Thunks*>(state->user)->read(address);
        }
    };

public:
    struct Program : Xbyak::CodeGenerator {
        explicit Program(std::span<const Word> code, bool trace_pc_)
            : Xbyak::CodeGenerator(1 << 20, Xbyak::AutoGrow), trace_pc{trace_pc_} {
            Generate(code);
            ready();
            entry = getCode<Word (*)(State*)>();
        }

        Word (*entry)(State*) = nullptr;
        Word zero_regs_count = 24;

    private:
        using Decoded = TuringMacroInterpreter::Decoded;
#ifdef _WIN32
        const Xbyak::Reg64 arg0 = rcx, arg1 = rdx, arg2 = r8;
#else
        const Xbyak::Reg64 arg0 = rdi, arg1 = rsi, arg2 = rdx;
#endif
        // rbx: State*; rbp: State::params; r12d/r13d: FIFO loads; r14d/r15d: ALU results.
        const Xbyak::Reg64 st = rbx;
        const Xbyak::Reg64 params_reg = rbp;

        static constexpr std::size_t RegOffset(Word reg) {
            return offsetof(State, regs) + reg * sizeof(Word);
        }

        static std::optional<Word> ConstOutput(const Decoded& d, Word selector) {
            switch (selector) {
            case 5: return d.imm[0];
            case 6: return d.imm[1];
            case 8: return d.imm[0] >> 12;
            case 9: return d.imm[1] >> 12;
            case 10: return (d.imm[0] << 16) | d.imm[1];
            default: return std::nullopt;
            }
        }

        void Generate(std::span<const Word> code) {
            const Word count = static_cast<Word>(code.size() / 3);
            labels.resize(count);
            std::vector<Decoded> decoded(count);
            for (Word pc = 0; pc < count; ++pc) {
                decoded[pc] = TuringMacroInterpreter::Decode(
                    {code[pc * 3 + 2], code[pc * 3 + 1], code[pc * 3]});
            }
            Analyze(decoded);
            push(rbx); push(rbp); push(r12); push(r13); push(r14); push(r15);
            sub(rsp, 40);
            mov(st, arg0);
            mov(params_reg, qword[st + offsetof(State, params)]);
            mov(eax, dword[st + offsetof(State, start)]);
            cmp(eax, count);
            jae(fail_outside, T_NEAR);
            lea(rcx, ptr[rip + table]);
            jmp(ptr[rcx + rax * 8]);

            for (Word pc = 0; pc < count; ++pc) {
                L(labels[pc]);
                if (trace_pc) {
                    mov(dword[st + offsetof(State, last_pc)], pc);
                }
                Instruction(pc, count, decoded[pc]);
            }

            // Dispatch on eax (the next pc). Every backward edge comes through here, so the
            // instruction limit is counted here.
            L(dispatch);
            sub(dword[st + offsetof(State, steps)], 1);
            jz(fail_steps, T_NEAR);
            cmp(eax, count);
            jae(fail_outside, T_NEAR);
            lea(rcx, ptr[rip + table]);
            jmp(ptr[rcx + rax * 8]);

            L(success);
            xor_(eax, eax);
            L(leave);
            add(rsp, 40);
            pop(r15); pop(r14); pop(r13); pop(r12); pop(rbp); pop(rbx);
            ret();
            const auto fail_with = [&](Xbyak::Label& label, Word error) {
                L(label);
                if (trace_pc) {
                    if (error != OutsideCode && error != StepLimit) {
                        mov(eax, dword[st + offsetof(State, last_pc)]);
                    }
                    mov(dword[st + offsetof(State, fail_pc)], eax);
                }
                mov(eax, error);
                jmp(leave, T_NEAR);
            };
            fail_with(fail_underflow, FifoUnderflow);
            fail_with(fail_source, InvalidSource);
            fail_with(fail_destination, InvalidDestination);
            fail_with(fail_extended, UnsupportedExtended);
            fail_with(fail_merge, InvalidMerge);
            fail_with(fail_loop, InvalidLoop);
            fail_with(fail_dread, DataRamReadOutOfBounds);
            fail_with(fail_dwrite, DataRamWriteOutOfBounds);
            fail_with(fail_output, InvalidOutput);
            fail_with(fail_emit, UnsupportedEmit);
            fail_with(fail_outside, OutsideCode);
            fail_with(fail_steps, StepLimit);

            align(8);
            L(table);
            for (Word pc = 0; pc < count; ++pc) {
                putL(labels[pc]);
            }
        }

        // Loads MME register `reg` (as an operand of `lane`) into `dst`.
        void Get(const Xbyak::Reg32& dst, const Decoded& d, Word reg, Word lane) {
            if (reg < 24) {
                mov(dst, dword[st + RegOffset(reg)]);
                return;
            }
            switch (reg) {
            case 24: xor_(dst, dst); return;
            case 25: mov(dst, Word(std::int32_t(std::int16_t(d.imm[lane])))); return;
            case 26: mov(dst, Word(std::int32_t(std::int16_t(d.imm[1 - lane])))); return;
            case 27: mov(dst, (d.imm[0] << 16) | d.imm[1]); return;
            case 28: mov(dst, r12d); return;
            case 29: mov(dst, r13d); return;
            default: jmp(fail_source, T_NEAR); return;
            }
        }

        static bool IsFlow(Word op) {
            return op >= 23 && op <= 29;
        }

        // Where a loop can end (its back edge is checked only there) and which instructions can
        // run right after an END (only those check for the end of the macro).
        void Analyze(const std::vector<Decoded>& decoded) {
            const Word count = static_cast<Word>(decoded.size());
            loop_end.assign(count, false);
            after_end.assign(count, false);
            Word max_read_reg_plus_one = 0;
            const auto note_read = [&](Word reg) {
                if (reg < 24 && reg + 1 > max_read_reg_plus_one) {
                    max_read_reg_plus_one = reg + 1;
                }
            };
            for (Word pc = 0; pc < count; ++pc) {
                const Decoded& d = decoded[pc];
                if (d.pred_mode) {
                    note_read(d.pred_reg);
                }
                for (Word lane = 0; lane < 2; ++lane) {
                    note_read(d.src_a[lane]);
                    note_read(d.src_b[lane]);
                }
            }
            zero_regs_count = max_read_reg_plus_one;
            std::vector<Word> loop_starts_of_end(count, ~0U);
            const auto mark = [&](std::vector<bool>& set, std::int64_t pc) {
                if (pc >= 0 && pc < count) set[static_cast<std::size_t>(pc)] = true;
            };
            for (Word pc = 0; pc < count; ++pc) {
                for (Word lane = 0; lane < 2; ++lane) {
                    const Decoded& d = decoded[pc];
                    if (d.op[lane] == 23 && d.imm[lane] >= 2 && pc + d.imm[lane] - 1 < count) {
                        loop_end[pc + d.imm[lane] - 1] = true;
                    }
                }
            }
            for (Word pc = 0; pc < count; ++pc) {
                const Decoded& d = decoded[pc];
                if (!d.end) continue;
                mark(after_end, std::int64_t{pc} + 1);
                for (Word lane = 0; lane < 2; ++lane) {
                    const Word imm = d.imm[lane];
                    switch (d.op[lane]) {
                    case 23: mark(after_end, std::int64_t{pc} + imm); break;
                    case 24: mark(after_end, std::int64_t{pc} + (imm & 0x7fff)); break;
                    case 25: case 26: case 27: case 28: case 29:
                        mark(after_end, std::int64_t{pc} + (std::int32_t(imm << 19) >> 19));
                        break;
                    default: break;
                    }
                }
            }
            // An END at a loop's last instruction can be followed by the loop's second one.
            for (Word pc = 0; pc < count; ++pc) {
                for (Word lane = 0; lane < 2; ++lane) {
                    const Decoded& d = decoded[pc];
                    if (d.op[lane] == 23 && d.imm[lane] >= 2) {
                        const Word end = pc + d.imm[lane] - 1;
                        if (end < count && decoded[end].end) mark(after_end, std::int64_t{pc} + 1);
                    }
                }
            }
        }

        void Instruction(Word pc, Word count, const Decoded& d) {
            // FIFO loads, in lane order.
            for (Word i = 0; i < 2; ++i) {
                const Xbyak::Reg32 load = i == 0 ? r12d : r13d;
                if (!d.load[i]) {
                    xor_(load, load);
                    continue;
                }
                mov(eax, dword[st + offsetof(State, consumed)]);
                cmp(eax, dword[st + offsetof(State, params_size)]);
                jae(fail_underflow, T_NEAR);
                mov(load, dword[params_reg + rax * 4]);
                inc(eax);
                mov(dword[st + offsetof(State, consumed)], eax);
            }
            if (!d.pred_mode) {
                Body(pc, count, d, 15, true);
                return;
            }
            Xbyak::Label when_false;
            Get(eax, d, d.pred_reg, 0);
            test(eax, eax);
            jz(when_false, T_NEAR);
            Body(pc, count, d, d.mask_true, false);
            L(when_false);
            Body(pc, count, d, d.mask_false, true);
        }

        void Body(Word pc, Word count, const Decoded& d, Word mask, bool falls_through) {
            // An inactive lane's result reads as 0 when an output selects it.
            for (Word lane = 0; lane < 2; ++lane) {
                if (mask & (1U << lane)) continue;
                bool selected = false;
                for (Word out = 0; out < 2; ++out) {
                    if (!(mask & (4U << out))) continue;
                    selected |= d.out_method[out] == lane + 1 || d.out_emit[out] == lane + 1;
                }
                if (selected) {
                    xor_(lane == 0 ? r14d : r15d, lane == 0 ? r14d : r15d);
                }
            }
            const bool flow = ((mask & 1) && IsFlow(d.op[0])) || ((mask & 2) && IsFlow(d.op[1]));
            if (flow) {
                mov(dword[st + offsetof(State, next_pc)], pc + 1);
                mov(byte[st + offsetof(State, cancel_end)], 0);
            }
            // Lane 1's operands are read before lane 0 commits its destination (or calls out).
            const bool lane0_active = (mask & 1) != 0;
            const bool early_operands =
                (mask & 2) && lane0_active &&
                (d.op[0] == 22 || (d.dst[0] < 24 && (d.dst[0] == d.src_a[1] || d.dst[0] == d.src_b[1])));
            if (early_operands) {
                Get(eax, d, d.src_a[1], 1);
                mov(dword[st + offsetof(State, scratch_x)], eax);
                Get(eax, d, d.src_b[1], 1);
                mov(dword[st + offsetof(State, scratch_y)], eax);
            }
            for (Word lane = 0; lane < 2; ++lane) {
                if (!(mask & (1U << lane))) {
                    continue;
                }
                if (lane == 1 && early_operands) {
                    mov(ecx, dword[st + offsetof(State, scratch_x)]);
                    mov(edx, dword[st + offsetof(State, scratch_y)]);
                } else {
                    Get(ecx, d, d.src_a[lane], lane);
                    Get(edx, d, d.src_b[lane], lane);
                }
                Lane(pc, d, lane);
                // eax holds the lane's value.
                mov(lane == 0 ? r14d : r15d, eax);
                if (d.dst[lane] < 24) {
                    mov(dword[st + RegOffset(d.dst[lane])], eax);
                } else if (d.dst[lane] != 24) {
                    jmp(fail_destination, T_NEAR);
                }
            }
            for (Word lane = 0; lane < 2; ++lane) {
                if (!(mask & (4U << lane))) {
                    continue;
                }
                std::optional<std::pair<Word, Word>> const_method;
                if (d.out_method[lane]) {
                    if (const auto imm_val = ConstOutput(d, d.out_method[lane])) {
                        const Word m = *imm_val & 0xfff;
                        const Word method_inc = (*imm_val >> 12) & 15;
                        mov(dword[st + offsetof(State, method)], m);
                        mov(dword[st + offsetof(State, increment)], method_inc);
                        if (m < 0xe00 && m != 0x157 && m != 0x158) {
                            const_method = std::pair{m, method_inc};
                        }
                    } else {
                        Output(eax, d, d.out_method[lane]);
                        mov(ecx, eax);
                        and_(ecx, 0xfff);
                        mov(dword[st + offsetof(State, method)], ecx);
                        shr(eax, 12);
                        and_(eax, 15);
                        mov(dword[st + offsetof(State, increment)], eax);
                    }
                }
                if (d.out_emit[lane]) {
                    Output(eax, d, d.out_emit[lane]);
                    Xbyak::Label try_fast_append, slow_emit, done_emit;
                    if (const_method) {
                        const Word m = const_method->first;
                        const Word method_inc = const_method->second;
                        static_assert(sizeof(bool) == 1);
                        if (m >= 0x8e4 && m < 0x8f4) {
                            // Inline start (word 0 via inline or StartCbWords leaf thunk) and
                            // O(1) cb_mode append of a Maxwell3D const_buffer.buffer[0..15] burst.
                            const std::uint8_t off = static_cast<std::uint8_t>(m - 0x8e4);
                            Xbyak::Label cb_append_check, cb_commit, cb_start_thunk;
                            Xbyak::Label cb_mode_not0, cb_mode_mixed;
                            mov(rdx, qword[st + offsetof(State, fast_regs)]);
                            test(rdx, rdx);
                            jz(slow_emit, T_NEAR);
                            mov(r8, qword[st + offsetof(State, fast_cb_words)]);
                            test(r8, r8);
                            jz(slow_emit, T_NEAR);
                            mov(rcx, qword[st + offsetof(State, fast_ctx)]);
                            mov(r9, qword[rcx + offsetof(FastSkipContext, cb_count)]);
                            mov(r11d, dword[r9]);
                            test(r11d, r11d);
                            jnz(cb_append_check, T_NEAR);
                            mov(r10, qword[rcx + offsetof(FastSkipContext, state_count)]);
                            cmp(dword[r10], 0);
                            jne(cb_start_thunk, T_NEAR);
                            mov(r10, qword[rcx + offsetof(FastSkipContext, cb_bind_count)]);
                            cmp(dword[r10], 0);
                            jne(cb_start_thunk, T_NEAR);
                            mov(r10d, dword[rdx + 0x8e1 * 4]);
                            shl(r10, 32);
                            mov(r11d, dword[rdx + 0x8e2 * 4]);
                            or_(r10, r11);
                            mov(r11d, dword[rdx + 0x8e3 * 4]);
                            add(r10, r11);
                            mov(r11, qword[rcx + offsetof(FastSkipContext, cb_start_gpu_addr)]);
                            mov(qword[r11], r10);
                            mov(r11, qword[rcx + offsetof(FastSkipContext, cb_page_bytes_left)]);
                            mov(dword[r11], 0);
                            mov(r10b, byte[st + offsetof(State, fast_draw_pending)]);
                            mov(r11, qword[rcx + offsetof(FastSkipContext, cb_draw_pending)]);
                            mov(byte[r11], r10b);
                            mov(r11, qword[rcx + offsetof(FastSkipContext, cb_first_off)]);
                            mov(byte[r11], off);
                            mov(r11, qword[rcx + offsetof(FastSkipContext, cb_mode)]);
                            mov(byte[r11], 0);
                            mov(qword[st + offsetof(State, fast_state_writes)], 0);
                            mov(qword[st + offsetof(State, fast_cb_binds)], 0);
                            xor_(r11d, r11d);
                            jmp(cb_commit, T_NEAR);

                            L(cb_append_check);
                            cmp(r11d, dword[rcx + offsetof(FastSkipContext, cb_max_words)]);
                            jae(cb_start_thunk, T_NEAR);
                            mov(r10, qword[rcx + offsetof(FastSkipContext, cb_mode)]);
                            movzx(r8d, byte[r10]);
                            test(r8d, r8d);
                            jnz(cb_mode_not0, T_NEAR);
                            mov(r8, qword[rcx + offsetof(FastSkipContext, cb_first_off)]);
                            movzx(r8d, byte[r8]);
                            cmp(r8d, off);
                            je(cb_commit, T_NEAR);
                            cmp(r11d, 1);
                            jne(slow_emit, T_NEAR);
                            add(r8d, 1);
                            and_(r8d, 15);
                            cmp(r8d, off);
                            jne(slow_emit, T_NEAR);
                            mov(byte[r10], 1);
                            jmp(cb_commit, T_NEAR);

                            L(cb_mode_not0);
                            cmp(r8d, 1);
                            jne(cb_mode_mixed, T_NEAR);
                            mov(r8, qword[rcx + offsetof(FastSkipContext, cb_first_off)]);
                            movzx(r8d, byte[r8]);
                            add(r8d, r11d);
                            and_(r8d, 15);
                            cmp(r8d, off);
                            jne(slow_emit, T_NEAR);
                            jmp(cb_commit, T_NEAR);

                            L(cb_mode_mixed);
                            mov(r8, qword[rcx + offsetof(FastSkipContext, cb_offsets)]);
                            mov(byte[r8 + r11], off);

                            L(cb_commit);
                            mov(dword[rdx + m * 4], eax);
                            add(dword[rdx + 0x8e3 * 4], 4);
                            mov(rdx, qword[rcx + offsetof(FastSkipContext, shadow)]);
                            mov(dword[rdx + m * 4], eax);
                            mov(r8, qword[st + offsetof(State, fast_cb_words)]);
                            mov(dword[r8 + r11 * 4], eax);
                            add(r11d, 1);
                            mov(dword[r9], r11d);
                            jmp(done_emit, T_NEAR);

                            L(cb_start_thunk);
                            mov(r10, qword[st + offsetof(State, start_cb_words)]);
                            test(r10, r10);
                            jz(slow_emit, T_NEAR);
                            mov(arg2.cvt32(), eax);
                            mov(arg1.cvt32(), static_cast<Word>(off));
                            mov(arg0, st);
                            call(r10);
                            jmp(done_emit, T_NEAR);
                        } else if (m >= 0x904 && m <= 0x924 && ((m - 0x904) & 7) == 0) {
                            // Inline Maxwell3D bind_groups[0..4].raw_config with dedup & RegOnlyFlag
                            // coalescing into 16-byte PendingCbBind.
                            const Word stage = (m - 0x904) >> 3;
                            const Word stage_slot_base = stage * 18;
                            const Word stage_bits = stage << 28;
                            const Word reg_only_meta = 0x80000000U | stage_bits;
                            Xbyak::Label cb_bind_ready, cb_bind_changed, cb_bind_dedup;
                            Xbyak::Label cb_bind_reg_only, cb_bind_reg_append;
                            Xbyak::Label cb_bind_chg_append, cb_bind_chg_commit;
                            Xbyak::Label cb_bind_chg_disabled, cb_bind_chg_write;
                            mov(rdx, qword[st + offsetof(State, fast_regs)]);
                            test(rdx, rdx);
                            jz(slow_emit, T_NEAR);
                            mov(r8, qword[st + offsetof(State, fast_cb_binds)]);
                            test(r8, r8);
                            jnz(cb_bind_ready, T_NEAR);
                            cmp(byte[st + offsetof(State, fast_cb_bind_eligible)], 0);
                            je(slow_emit, T_NEAR);
                            mov(r10, qword[st + offsetof(State, flush_cb_for_state)]);
                            test(r10, r10);
                            jz(slow_emit, T_NEAR);
                            mov(dword[st + offsetof(State, scratch_x)], eax);
                            mov(arg0, st);
                            call(r10);
                            mov(eax, dword[st + offsetof(State, scratch_x)]);
                            mov(rdx, qword[st + offsetof(State, fast_regs)]);
                            mov(r8, qword[st + offsetof(State, fast_cb_binds)]);
                            test(r8, r8);
                            jz(slow_emit, T_NEAR);

                            L(cb_bind_ready);
                            mov(r10d, eax);
                            shr(r10d, 4);
                            and_(r10d, 0x1f);
                            cmp(r10d, 18);
                            jae(slow_emit, T_NEAR);
                            mov(r11d, dword[rdx + 0x8e0 * 4]);
                            test(r11d, 0xF0000000U);
                            jnz(slow_emit, T_NEAR);
                            mov(rcx, qword[st + offsetof(State, fast_ctx)]);
                            mov(r9, qword[rcx + offsetof(FastSkipContext, cb_bound)]);
                            if (stage_slot_base != 0) {
                                add(r10d, stage_slot_base);
                            }
                            shl(r10, 4);
                            add(r9, r10);
                            mov(r10d, eax);
                            and_(r10d, 1);
                            lea(r10d, ptr[r10 + 0x100]);
                            cmp(word[r9 + 12], r10w);
                            jne(cb_bind_changed, T_NEAR);
                            cmp(r10d, 0x100);
                            je(cb_bind_dedup, T_NEAR);
                            cmp(dword[r9 + 8], r11d);
                            jne(cb_bind_changed, T_NEAR);
                            mov(r10d, dword[rdx + 0x8e1 * 4]);
                            shl(r10, 32);
                            mov(r11d, dword[rdx + 0x8e2 * 4]);
                            or_(r10, r11);
                            cmp(qword[r9 + 0], r10);
                            jne(cb_bind_changed, T_NEAR);

                            L(cb_bind_dedup);
                            cmp(dword[rdx + m * 4], eax);
                            jne(cb_bind_reg_only, T_NEAR);
                            mov(r10, qword[rcx + offsetof(FastSkipContext, shadow)]);
                            cmp(dword[r10 + m * 4], eax);
                            je(done_emit, T_NEAR);

                            L(cb_bind_reg_only);
                            mov(r9, qword[rcx + offsetof(FastSkipContext, cb_bind_count)]);
                            mov(r11d, dword[r9]);
                            test(r11d, r11d);
                            jz(cb_bind_reg_append, T_NEAR);
                            lea(r10d, ptr[r11 - 1]);
                            shl(r10, 4);
                            add(r10, r8);
                            cmp(dword[r10 + 4], reg_only_meta);
                            jne(cb_bind_reg_append, T_NEAR);
                            mov(dword[r10 + 0], eax);
                            mov(dword[rdx + m * 4], eax);
                            mov(r10, qword[rcx + offsetof(FastSkipContext, shadow)]);
                            mov(dword[r10 + m * 4], eax);
                            jmp(done_emit, T_NEAR);

                            L(cb_bind_reg_append);
                            cmp(r11d, dword[rcx + offsetof(FastSkipContext, cb_bind_max)]);
                            jae(slow_emit, T_NEAR);
                            mov(r10, r11);
                            shl(r10, 4);
                            add(r10, r8);
                            mov(dword[r10 + 0], eax);
                            mov(dword[r10 + 4], reg_only_meta);
                            mov(qword[r10 + 8], 0);
                            add(r11d, 1);
                            mov(dword[r9], r11d);
                            mov(dword[rdx + m * 4], eax);
                            mov(r10, qword[rcx + offsetof(FastSkipContext, shadow)]);
                            mov(dword[r10 + m * 4], eax);
                            jmp(done_emit, T_NEAR);

                            L(cb_bind_changed);
                            mov(r10, qword[rcx + offsetof(FastSkipContext, cb_bind_count)]);
                            mov(r11d, dword[r10]);
                            test(r11d, r11d);
                            jz(cb_bind_chg_append, T_NEAR);
                            lea(r10d, ptr[r11 - 1]);
                            shl(r10, 4);
                            add(r10, r8);
                            cmp(dword[r10 + 4], reg_only_meta);
                            je(cb_bind_chg_commit, T_NEAR);

                            L(cb_bind_chg_append);
                            cmp(r11d, dword[rcx + offsetof(FastSkipContext, cb_bind_max)]);
                            jae(slow_emit, T_NEAR);
                            mov(r10, r11);
                            shl(r10, 4);
                            add(r10, r8);
                            add(r11d, 1);

                            L(cb_bind_chg_commit);
                            mov(r8, qword[rcx + offsetof(FastSkipContext, cb_bind_count)]);
                            mov(dword[r8], r11d);
                            mov(r8d, dword[rdx + 0x8e1 * 4]);
                            shl(r8, 32);
                            mov(r11d, dword[rdx + 0x8e2 * 4]);
                            or_(r8, r11);
                            mov(r11d, dword[rdx + 0x8e0 * 4]);
                            mov(dword[r10 + 0], eax);
                            mov(qword[r10 + 8], r8);
                            test(eax, 1);
                            jz(cb_bind_chg_disabled, T_NEAR);
                            mov(qword[r9 + 0], r8);
                            mov(dword[r9 + 8], r11d);
                            mov(word[r9 + 12], 0x0101);
                            jmp(cb_bind_chg_write, T_NEAR);

                            L(cb_bind_chg_disabled);
                            mov(qword[r9 + 0], 0);
                            mov(dword[r9 + 8], 0);
                            mov(word[r9 + 12], 0x0100);

                            L(cb_bind_chg_write);
                            if (stage_bits != 0) {
                                or_(r11d, stage_bits);
                            }
                            mov(dword[r10 + 4], r11d);
                            mov(dword[rdx + m * 4], eax);
                            mov(r10, qword[rcx + offsetof(FastSkipContext, shadow)]);
                            mov(dword[r10 + m * 4], eax);
                            jmp(done_emit, T_NEAR);
                        } else if (m == 0x6d) {
                            // KeplerCompute inline 64-word data_upload (0x6d) staging.
                            mov(rdx, qword[st + offsetof(State, fast_regs)]);
                            test(rdx, rdx);
                            jz(slow_emit, T_NEAR);
                            mov(r8, qword[st + offsetof(State, fast_upload_words)]);
                            test(r8, r8);
                            jz(slow_emit, T_NEAR);
                            test(byte[rdx + 0x6c * 4], 1);
                            jz(slow_emit, T_NEAR);
                            cmp(dword[rdx + 0x61 * 4], 1);
                            jne(slow_emit, T_NEAR);
                            mov(r9, qword[st + offsetof(State, fast_ctx)]);
                            mov(r10, qword[r9 + offsetof(FastSkipContext, upload_count)]);
                            mov(r11d, dword[r10]);
                            cmp(r11d, dword[r9 + offsetof(FastSkipContext, upload_max)]);
                            jae(slow_emit, T_NEAR);
                            mov(dword[rdx + 0x6d * 4], eax);
                            mov(dword[r8 + r11 * 4], eax);
                            add(r11d, 1);
                            mov(dword[r10], r11d);
                            mov(qword[st + offsetof(State, fast_state_writes)], 0);
                            jmp(done_emit, T_NEAR);
                        } else if (m == 0x585) {
                            // Inline Maxwell3D draw.end skip inside an instance loop when reg and
                            // shadow already match the emitted value (mirrors FrontSkipsLoopWrite).
                            mov(rdx, qword[st + offsetof(State, fast_regs)]);
                            test(rdx, rdx);
                            jz(slow_emit, T_NEAR);
                            cmp(byte[st + offsetof(State, fast_instance_loop)], 0);
                            je(slow_emit, T_NEAR);
                            cmp(dword[rdx + m * 4], eax);
                            jne(slow_emit, T_NEAR);
                            mov(rcx, qword[st + offsetof(State, fast_ctx)]);
                            mov(r9, qword[rcx + offsetof(FastSkipContext, shadow)]);
                            test(r9, r9);
                            jz(slow_emit, T_NEAR);
                            cmp(dword[r9 + m * 4], eax);
                            je(done_emit, T_NEAR);
                            jmp(slow_emit, T_NEAR);
                        } else {
                            Xbyak::Label try_compute_plain, state_ready;
                            mov(rdx, qword[st + offsetof(State, fast_regs)]);
                            test(rdx, rdx);
                            jz(slow_emit, T_NEAR);
                            mov(rcx, qword[st + offsetof(State, fast_ctx)]);
                            mov(r8, qword[rcx + offsetof(FastSkipContext, non_exec)]);
                            movzx(r10d, byte[r8 + m]);
                            test(r10d, r10d);
                            jz(slow_emit, T_NEAR);
                            mov(r9, qword[rcx + offsetof(FastSkipContext, shadow)]);
                            test(r9, r9);
                            jz(try_compute_plain, T_NEAR);
                            cmp(dword[rdx + m * 4], eax);
                            jne(try_fast_append);
                            cmp(r10d, 3);
                            je(slow_emit, T_NEAR);
                            cmp(dword[r9 + m * 4], eax);
                            je(done_emit, T_NEAR);

                            L(try_fast_append);
                            Xbyak::Label append_allowed;
                            cmp(r10d, 1);
                            je(append_allowed);
                            cmp(byte[st + offsetof(State, fast_draw_pending)], 0);
                            jne(slow_emit, T_NEAR);
                            L(append_allowed);
                            // Inline changing non-exec state-write append for 0 <= cnt < max_writes
                            // (including cnt == 0, draw_pending == true, and FlushCbForState thunk).
                            mov(r8, qword[st + offsetof(State, fast_state_writes)]);
                            test(r8, r8);
                            jnz(state_ready, T_NEAR);
                            mov(r10, qword[st + offsetof(State, flush_cb_for_state)]);
                            test(r10, r10);
                            jz(slow_emit, T_NEAR);
                            mov(dword[st + offsetof(State, scratch_x)], eax);
                            mov(arg0, st);
                            call(r10);
                            mov(eax, dword[st + offsetof(State, scratch_x)]);
                            mov(rdx, qword[st + offsetof(State, fast_regs)]);
                            mov(rcx, qword[st + offsetof(State, fast_ctx)]);
                            mov(r9, qword[rcx + offsetof(FastSkipContext, shadow)]);
                            mov(r8, qword[st + offsetof(State, fast_state_writes)]);
                            test(r8, r8);
                            jz(slow_emit, T_NEAR);

                            L(state_ready);
                            mov(r10, qword[rcx + offsetof(FastSkipContext, state_count)]);
                            mov(r11d, dword[r10]);
                            cmp(r11d, dword[rcx + offsetof(FastSkipContext, state_max_writes)]);
                            jae(slow_emit, T_NEAR);
                            mov(dword[rdx + m * 4], eax);
                            mov(dword[r9 + m * 4], eax);
                            mov(edx, eax);
                            shl(rdx, 32);
                            or_(rdx, m);
                            mov(qword[r8 + r11 * 8], rdx);
                            lea(edx, ptr[r11 + 1]);
                            mov(dword[r10], edx);
                            mov(r8, qword[rcx + offsetof(FastSkipContext, method_meta)]);
                            mov(edx, dword[r8 + m * 4]);
                            Xbyak::Label set_flags, set_cur_flags, after_flags;
                            test(r11d, r11d);
                            jnz(set_flags, T_NEAR);
                            mov(r8, qword[rcx + offsetof(FastSkipContext, state_small_flags)]);
                            mov(word[r8], dx);
                            mov(al, byte[st + offsetof(State, fast_draw_pending)]);
                            mov(r8, qword[rcx + offsetof(FastSkipContext, state_anywhere)]);
                            or_(byte[r8], al);
                            jmp(after_flags, T_NEAR);

                            L(set_flags);
                            mov(r9, qword[rcx + offsetof(FastSkipContext, state_flags)]);
                            cmp(r11d, 1);
                            jne(set_cur_flags, T_NEAR);
                            mov(r8, qword[rcx + offsetof(FastSkipContext, state_small_flags)]);
                            movzx(eax, word[r8]);
                            movzx(r10d, al);
                            mov(r11d, r10d);
                            shr(r11d, 6);
                            mov(r8, qword[r9 + r11 * 8]);
                            bts(r8, r10);
                            mov(qword[r9 + r11 * 8], r8);
                            mov(r10d, eax);
                            shr(r10d, 8);
                            mov(r11d, r10d);
                            shr(r11d, 6);
                            mov(r8, qword[r9 + r11 * 8]);
                            bts(r8, r10);
                            mov(qword[r9 + r11 * 8], r8);

                            L(set_cur_flags);
                            movzx(r10d, dl);
                            mov(r11d, r10d);
                            shr(r11d, 6);
                            mov(r8, qword[r9 + r11 * 8]);
                            bts(r8, r10);
                            mov(qword[r9 + r11 * 8], r8);
                            mov(r10d, edx);
                            shr(r10d, 8);
                            and_(r10d, 0xff);
                            mov(r11d, r10d);
                            shr(r11d, 6);
                            mov(r8, qword[r9 + r11 * 8]);
                            bts(r8, r10);
                            mov(qword[r9 + r11 * 8], r8);

                            L(after_flags);
                            test(dword[rcx + offsetof(FastSkipContext, fast_draw_param_mask)], edx);
                            jnz(done_emit, T_NEAR);
                            mov(r8, qword[rcx + offsetof(FastSkipContext, state_break)]);
                            mov(dword[r8], m);
                            mov(r8, qword[rcx + offsetof(FastSkipContext, state_breaks)]);
                            mov(byte[r8], 1);
                            jmp(done_emit, T_NEAR);

                            L(try_compute_plain);
                            // KeplerCompute plain register (shadow == nullptr): skip same-value
                            // writes, else store regs[m] and append into Kind::ComputeState staging.
                            cmp(dword[rdx + m * 4], eax);
                            je(done_emit, T_NEAR);
                            mov(r8, qword[st + offsetof(State, fast_state_writes)]);
                            test(r8, r8);
                            jz(slow_emit, T_NEAR);
                            mov(r10, qword[rcx + offsetof(FastSkipContext, state_count)]);
                            mov(r11d, dword[r10]);
                            cmp(r11d, dword[rcx + offsetof(FastSkipContext, state_max_writes)]);
                            jae(slow_emit, T_NEAR);
                            mov(dword[rdx + m * 4], eax);
                            mov(edx, eax);
                            shl(rdx, 32);
                            or_(rdx, m);
                            mov(qword[r8 + r11 * 8], rdx);
                            lea(edx, ptr[r11 + 1]);
                            mov(dword[r10], edx);
                            jmp(done_emit, T_NEAR);
                        }

                        L(slow_emit);
                        mov(arg2.cvt32(), eax);
                        mov(arg1.cvt32(), m);
                        mov(arg0, st);
                        call(ptr[st + offsetof(State, emit)]);
                        test(al, al);
                        jz(fail_emit, T_NEAR);
                        mov(params_reg, qword[st + offsetof(State, params)]);
                        L(done_emit);
                        if (method_inc != 0) {
                            mov(dword[st + offsetof(State, method)], m + method_inc);
                        }
                    } else {
                        Xbyak::Label try_fast_cb, try_dyn_compute_plain, dyn_state_ready;
                        mov(ecx, dword[st + offsetof(State, method)]);
                        mov(rdx, qword[st + offsetof(State, fast_regs)]);
                        test(rdx, rdx);
                        jz(slow_emit, T_NEAR);
                        cmp(ecx, 0xe00);
                        jae(slow_emit, T_NEAR);
                        mov(r10, qword[st + offsetof(State, fast_ctx)]);
                        mov(r8, qword[r10 + offsetof(FastSkipContext, non_exec)]);
                        movzx(r11d, byte[r8 + rcx]);
                        test(r11d, r11d);
                        jz(try_fast_cb, T_NEAR);
                        mov(r9, qword[r10 + offsetof(FastSkipContext, shadow)]);
                        test(r9, r9);
                        jz(try_dyn_compute_plain, T_NEAR);
                        cmp(dword[rdx + rcx * 4], eax);
                        jne(try_fast_append);
                        cmp(r11d, 3);
                        je(slow_emit, T_NEAR);
                        cmp(dword[r9 + rcx * 4], eax);
                        je(done_emit, T_NEAR);

                        L(try_fast_append);
                        Xbyak::Label dyn_append_allowed;
                        cmp(r11d, 1);
                        je(dyn_append_allowed);
                        cmp(byte[st + offsetof(State, fast_draw_pending)], 0);
                        jne(slow_emit, T_NEAR);
                        L(dyn_append_allowed);
                        // Inline changing non-exec state-write append for 0 <= cnt < max_writes.
                        // ecx holds method (< 0xe00), eax holds value; both stay intact until commit.
                        mov(r8, qword[st + offsetof(State, fast_state_writes)]);
                        test(r8, r8);
                        jnz(dyn_state_ready, T_NEAR);
                        mov(r11, qword[st + offsetof(State, flush_cb_for_state)]);
                        test(r11, r11);
                        jz(slow_emit, T_NEAR);
                        mov(dword[st + offsetof(State, scratch_x)], eax);
                        mov(arg0, st);
                        call(r11);
                        mov(eax, dword[st + offsetof(State, scratch_x)]);
                        mov(ecx, dword[st + offsetof(State, method)]);
                        mov(rdx, qword[st + offsetof(State, fast_regs)]);
                        mov(r10, qword[st + offsetof(State, fast_ctx)]);
                        mov(r9, qword[r10 + offsetof(FastSkipContext, shadow)]);
                        mov(r8, qword[st + offsetof(State, fast_state_writes)]);
                        test(r8, r8);
                        jz(slow_emit, T_NEAR);

                        L(dyn_state_ready);
                        mov(r11, qword[r10 + offsetof(FastSkipContext, state_count)]);
                        mov(r11d, dword[r11]);
                        cmp(r11d, dword[r10 + offsetof(FastSkipContext, state_max_writes)]);
                        jae(slow_emit, T_NEAR);
                        mov(dword[rdx + rcx * 4], eax);
                        mov(dword[r9 + rcx * 4], eax);
                        mov(eax, eax);
                        shl(rax, 32);
                        or_(rax, rcx);
                        mov(qword[r8 + r11 * 8], rax);
                        mov(r8, qword[r10 + offsetof(FastSkipContext, state_count)]);
                        lea(eax, ptr[r11 + 1]);
                        mov(dword[r8], eax);
                        mov(r8, qword[r10 + offsetof(FastSkipContext, method_meta)]);
                        mov(edx, dword[r8 + rcx * 4]);
                        Xbyak::Label set_flags, set_cur_flags, after_flags;
                        test(r11d, r11d);
                        jnz(set_flags, T_NEAR);
                        mov(r8, qword[r10 + offsetof(FastSkipContext, state_small_flags)]);
                        mov(word[r8], dx);
                        mov(al, byte[st + offsetof(State, fast_draw_pending)]);
                        mov(r8, qword[r10 + offsetof(FastSkipContext, state_anywhere)]);
                        or_(byte[r8], al);
                        jmp(after_flags, T_NEAR);

                        L(set_flags);
                        mov(r9, qword[r10 + offsetof(FastSkipContext, state_flags)]);
                        cmp(r11d, 1);
                        jne(set_cur_flags, T_NEAR);
                        mov(r8, qword[r10 + offsetof(FastSkipContext, state_small_flags)]);
                        movzx(eax, word[r8]);
                        movzx(r10d, al);
                        mov(r11d, r10d);
                        shr(r11d, 6);
                        mov(r8, qword[r9 + r11 * 8]);
                        bts(r8, r10);
                        mov(qword[r9 + r11 * 8], r8);
                        mov(r10d, eax);
                        shr(r10d, 8);
                        mov(r11d, r10d);
                        shr(r11d, 6);
                        mov(r8, qword[r9 + r11 * 8]);
                        bts(r8, r10);
                        mov(qword[r9 + r11 * 8], r8);

                        L(set_cur_flags);
                        movzx(r10d, dl);
                        mov(r11d, r10d);
                        shr(r11d, 6);
                        mov(r8, qword[r9 + r11 * 8]);
                        bts(r8, r10);
                        mov(qword[r9 + r11 * 8], r8);
                        mov(r10d, edx);
                        shr(r10d, 8);
                        and_(r10d, 0xff);
                        mov(r11d, r10d);
                        shr(r11d, 6);
                        mov(r8, qword[r9 + r11 * 8]);
                        bts(r8, r10);
                        mov(qword[r9 + r11 * 8], r8);

                        L(after_flags);
                        mov(r10, qword[st + offsetof(State, fast_ctx)]);
                        test(dword[r10 + offsetof(FastSkipContext, fast_draw_param_mask)], edx);
                        jnz(done_emit, T_NEAR);
                        mov(r8, qword[r10 + offsetof(FastSkipContext, state_break)]);
                        mov(dword[r8], ecx);
                        mov(r8, qword[r10 + offsetof(FastSkipContext, state_breaks)]);
                        mov(byte[r8], 1);
                        jmp(done_emit, T_NEAR);

                        L(try_dyn_compute_plain);
                        // KeplerCompute plain register (shadow == nullptr): ecx=method, eax=value.
                        cmp(dword[rdx + rcx * 4], eax);
                        je(done_emit, T_NEAR);
                        mov(r8, qword[st + offsetof(State, fast_state_writes)]);
                        test(r8, r8);
                        jz(slow_emit, T_NEAR);
                        mov(r9, qword[r10 + offsetof(FastSkipContext, state_count)]);
                        mov(r11d, dword[r9]);
                        cmp(r11d, dword[r10 + offsetof(FastSkipContext, state_max_writes)]);
                        jae(slow_emit, T_NEAR);
                        mov(dword[rdx + rcx * 4], eax);
                        mov(eax, eax);
                        shl(rax, 32);
                        or_(rax, rcx);
                        mov(qword[r8 + r11 * 8], rax);
                        lea(eax, ptr[r11 + 1]);
                        mov(dword[r9], eax);
                        jmp(done_emit, T_NEAR);

                        L(try_fast_cb);
                        // Dynamic exec fast paths:
                        // 1) Maxwell3D const_buffer.buffer[0..15] (0x8e4..0x8f3)
                        // 2) Maxwell3D bind_groups[0..4].raw_config (0x904..0x924)
                        // 3) KeplerCompute data_upload (0x6d)
                        // ecx (method) and eax (value) stay intact on every branch to slow_emit.
                        Xbyak::Label try_dyn_cb_bind, try_dyn_compute_upload;
                        mov(r11d, ecx);
                        sub(r11d, 0x8e4);
                        cmp(r11d, 16);
                        jae(try_dyn_cb_bind, T_NEAR);
                        mov(r8, qword[st + offsetof(State, fast_cb_words)]);
                        test(r8, r8);
                        jz(slow_emit, T_NEAR);
                        mov(r9, qword[r10 + offsetof(FastSkipContext, cb_count)]);
                        mov(r11d, dword[r9]);
                        Xbyak::Label dyn_cb_append_check, dyn_cb_commit, dyn_cb_start_thunk;
                        Xbyak::Label dyn_cb_mode_not0, dyn_cb_mode_mixed;
                        test(r11d, r11d);
                        jnz(dyn_cb_append_check, T_NEAR);
                        mov(r8, qword[r10 + offsetof(FastSkipContext, state_count)]);
                        cmp(dword[r8], 0);
                        jne(dyn_cb_start_thunk, T_NEAR);
                        mov(r8, qword[r10 + offsetof(FastSkipContext, cb_bind_count)]);
                        cmp(dword[r8], 0);
                        jne(dyn_cb_start_thunk, T_NEAR);
                        mov(r8d, dword[rdx + 0x8e1 * 4]);
                        shl(r8, 32);
                        mov(r11d, dword[rdx + 0x8e2 * 4]);
                        or_(r8, r11);
                        mov(r11d, dword[rdx + 0x8e3 * 4]);
                        add(r8, r11);
                        mov(r11, qword[r10 + offsetof(FastSkipContext, cb_start_gpu_addr)]);
                        mov(qword[r11], r8);
                        mov(r11, qword[r10 + offsetof(FastSkipContext, cb_page_bytes_left)]);
                        mov(dword[r11], 0);
                        mov(r8b, byte[st + offsetof(State, fast_draw_pending)]);
                        mov(r11, qword[r10 + offsetof(FastSkipContext, cb_draw_pending)]);
                        mov(byte[r11], r8b);
                        mov(r8d, ecx);
                        sub(r8d, 0x8e4);
                        mov(r11, qword[r10 + offsetof(FastSkipContext, cb_first_off)]);
                        mov(byte[r11], r8b);
                        mov(r11, qword[r10 + offsetof(FastSkipContext, cb_mode)]);
                        mov(byte[r11], 0);
                        mov(qword[st + offsetof(State, fast_state_writes)], 0);
                        mov(qword[st + offsetof(State, fast_cb_binds)], 0);
                        xor_(r11d, r11d);
                        jmp(dyn_cb_commit, T_NEAR);

                        L(dyn_cb_append_check);
                        cmp(r11d, dword[r10 + offsetof(FastSkipContext, cb_max_words)]);
                        jae(dyn_cb_start_thunk, T_NEAR);
                        mov(r8, qword[r10 + offsetof(FastSkipContext, cb_mode)]);
                        movzx(edx, byte[r8]);
                        test(edx, edx);
                        jnz(dyn_cb_mode_not0, T_NEAR);
                        mov(rdx, qword[r10 + offsetof(FastSkipContext, cb_first_off)]);
                        movzx(edx, byte[rdx]);
                        add(edx, 0x8e4);
                        cmp(edx, ecx);
                        je(dyn_cb_commit, T_NEAR);
                        cmp(r11d, 1);
                        jne(slow_emit, T_NEAR);
                        sub(edx, 0x8e4);
                        add(edx, 1);
                        and_(edx, 15);
                        add(edx, 0x8e4);
                        cmp(edx, ecx);
                        jne(slow_emit, T_NEAR);
                        mov(byte[r8], 1);
                        jmp(dyn_cb_commit, T_NEAR);

                        L(dyn_cb_mode_not0);
                        cmp(edx, 1);
                        jne(dyn_cb_mode_mixed, T_NEAR);
                        mov(rdx, qword[r10 + offsetof(FastSkipContext, cb_first_off)]);
                        movzx(edx, byte[rdx]);
                        add(edx, r11d);
                        and_(edx, 15);
                        add(edx, 0x8e4);
                        cmp(edx, ecx);
                        jne(slow_emit, T_NEAR);
                        jmp(dyn_cb_commit, T_NEAR);

                        L(dyn_cb_mode_mixed);
                        mov(r8, qword[r10 + offsetof(FastSkipContext, cb_offsets)]);
                        lea(edx, ptr[rcx - 0x8e4]);
                        mov(byte[r8 + r11], dl);

                        L(dyn_cb_commit);
                        mov(rdx, qword[st + offsetof(State, fast_regs)]);
                        mov(dword[rdx + rcx * 4], eax);
                        add(dword[rdx + 0x8e3 * 4], 4);
                        mov(rdx, qword[r10 + offsetof(FastSkipContext, shadow)]);
                        mov(dword[rdx + rcx * 4], eax);
                        mov(r8, qword[st + offsetof(State, fast_cb_words)]);
                        mov(dword[r8 + r11 * 4], eax);
                        add(r11d, 1);
                        mov(dword[r9], r11d);
                        jmp(done_emit, T_NEAR);

                        L(dyn_cb_start_thunk);
                        mov(r10, qword[st + offsetof(State, start_cb_words)]);
                        test(r10, r10);
                        jz(slow_emit, T_NEAR);
                        lea(r11d, ptr[rcx - 0x8e4]);
                        mov(arg2.cvt32(), eax);
                        mov(arg1.cvt32(), r11d);
                        mov(arg0, st);
                        call(r10);
                        jmp(done_emit, T_NEAR);

                        L(try_dyn_cb_bind);
                        mov(r11d, ecx);
                        sub(r11d, 0x904);
                        test(r11d, 7);
                        jnz(try_dyn_compute_upload, T_NEAR);
                        cmp(r11d, 32);
                        ja(try_dyn_compute_upload, T_NEAR);
                        Xbyak::Label dyn_cbb_ready, dyn_cbb_changed, dyn_cbb_dedup;
                        Xbyak::Label dyn_cbb_reg_only, dyn_cbb_reg_append;
                        Xbyak::Label dyn_cbb_chg_append, dyn_cbb_chg_commit;
                        Xbyak::Label dyn_cbb_chg_disabled, dyn_cbb_chg_write;
                        mov(r8, qword[st + offsetof(State, fast_cb_binds)]);
                        test(r8, r8);
                        jnz(dyn_cbb_ready, T_NEAR);
                        cmp(byte[st + offsetof(State, fast_cb_bind_eligible)], 0);
                        je(slow_emit, T_NEAR);
                        mov(r11, qword[st + offsetof(State, flush_cb_for_state)]);
                        test(r11, r11);
                        jz(slow_emit, T_NEAR);
                        mov(dword[st + offsetof(State, scratch_x)], eax);
                        mov(arg0, st);
                        call(r11);
                        mov(eax, dword[st + offsetof(State, scratch_x)]);
                        mov(ecx, dword[st + offsetof(State, method)]);
                        mov(rdx, qword[st + offsetof(State, fast_regs)]);
                        mov(r10, qword[st + offsetof(State, fast_ctx)]);
                        mov(r8, qword[st + offsetof(State, fast_cb_binds)]);
                        test(r8, r8);
                        jz(slow_emit, T_NEAR);

                        L(dyn_cbb_ready);
                        mov(r9d, eax);
                        shr(r9d, 4);
                        and_(r9d, 0x1f);
                        cmp(r9d, 18);
                        jae(slow_emit, T_NEAR);
                        mov(r11d, dword[rdx + 0x8e0 * 4]);
                        test(r11d, 0xF0000000U);
                        jnz(slow_emit, T_NEAR);
                        mov(r11d, ecx);
                        sub(r11d, 0x904);
                        shr(r11d, 3);
                        mov(dword[st + offsetof(State, scratch_y)], r11d);
                        lea(r11d, ptr[r11 + r11 * 8]);
                        lea(r9d, ptr[r9 + r11 * 2]);
                        shl(r9, 4);
                        add(r9, qword[r10 + offsetof(FastSkipContext, cb_bound)]);
                        mov(r11d, eax);
                        and_(r11d, 1);
                        lea(r11d, ptr[r11 + 0x100]);
                        cmp(word[r9 + 12], r11w);
                        jne(dyn_cbb_changed, T_NEAR);
                        cmp(r11d, 0x100);
                        je(dyn_cbb_dedup, T_NEAR);
                        mov(r11d, dword[rdx + 0x8e0 * 4]);
                        cmp(dword[r9 + 8], r11d);
                        jne(dyn_cbb_changed, T_NEAR);
                        mov(r10d, dword[rdx + 0x8e1 * 4]);
                        shl(r10, 32);
                        mov(r11d, dword[rdx + 0x8e2 * 4]);
                        or_(r10, r11);
                        cmp(qword[r9 + 0], r10);
                        jne(dyn_cbb_changed, T_NEAR);

                        L(dyn_cbb_dedup);
                        cmp(dword[rdx + rcx * 4], eax);
                        jne(dyn_cbb_reg_only, T_NEAR);
                        mov(r10, qword[st + offsetof(State, fast_ctx)]);
                        mov(r10, qword[r10 + offsetof(FastSkipContext, shadow)]);
                        cmp(dword[r10 + rcx * 4], eax);
                        je(done_emit, T_NEAR);

                        L(dyn_cbb_reg_only);
                        mov(r9, qword[st + offsetof(State, fast_ctx)]);
                        mov(r10d, dword[st + offsetof(State, scratch_y)]);
                        shl(r10d, 28);
                        or_(r10d, 0x80000000U);
                        mov(r11, qword[r9 + offsetof(FastSkipContext, cb_bind_count)]);
                        mov(r11d, dword[r11]);
                        test(r11d, r11d);
                        jz(dyn_cbb_reg_append, T_NEAR);
                        lea(edx, ptr[r11 - 1]);
                        shl(rdx, 4);
                        add(rdx, r8);
                        cmp(dword[rdx + 4], r10d);
                        jne(dyn_cbb_reg_append, T_NEAR);
                        mov(dword[rdx + 0], eax);
                        mov(rdx, qword[st + offsetof(State, fast_regs)]);
                        mov(dword[rdx + rcx * 4], eax);
                        mov(r10, qword[r9 + offsetof(FastSkipContext, shadow)]);
                        mov(dword[r10 + rcx * 4], eax);
                        jmp(done_emit, T_NEAR);

                        L(dyn_cbb_reg_append);
                        cmp(r11d, dword[r9 + offsetof(FastSkipContext, cb_bind_max)]);
                        jae(slow_emit, T_NEAR);
                        mov(rdx, r11);
                        shl(rdx, 4);
                        add(rdx, r8);
                        mov(dword[rdx + 0], eax);
                        mov(dword[rdx + 4], r10d);
                        mov(qword[rdx + 8], 0);
                        add(r11d, 1);
                        mov(r8, qword[r9 + offsetof(FastSkipContext, cb_bind_count)]);
                        mov(dword[r8], r11d);
                        mov(rdx, qword[st + offsetof(State, fast_regs)]);
                        mov(dword[rdx + rcx * 4], eax);
                        mov(r10, qword[r9 + offsetof(FastSkipContext, shadow)]);
                        mov(dword[r10 + rcx * 4], eax);
                        jmp(done_emit, T_NEAR);

                        L(dyn_cbb_changed);
                        mov(r10, qword[st + offsetof(State, fast_ctx)]);
                        mov(r11, qword[r10 + offsetof(FastSkipContext, cb_bind_count)]);
                        mov(r11d, dword[r11]);
                        test(r11d, r11d);
                        jz(dyn_cbb_chg_append, T_NEAR);
                        lea(edx, ptr[r11 - 1]);
                        shl(rdx, 4);
                        add(rdx, r8);
                        mov(r10d, dword[st + offsetof(State, scratch_y)]);
                        shl(r10d, 28);
                        or_(r10d, 0x80000000U);
                        cmp(dword[rdx + 4], r10d);
                        je(dyn_cbb_chg_commit, T_NEAR);
                        mov(r10, qword[st + offsetof(State, fast_ctx)]);

                        L(dyn_cbb_chg_append);
                        cmp(r11d, dword[r10 + offsetof(FastSkipContext, cb_bind_max)]);
                        jae(slow_emit, T_NEAR);
                        mov(rdx, r11);
                        shl(rdx, 4);
                        add(rdx, r8);
                        add(r11d, 1);

                        L(dyn_cbb_chg_commit);
                        mov(r10, qword[st + offsetof(State, fast_ctx)]);
                        mov(r8, qword[r10 + offsetof(FastSkipContext, cb_bind_count)]);
                        mov(dword[r8], r11d);
                        mov(r10, rdx);
                        mov(rdx, qword[st + offsetof(State, fast_regs)]);
                        mov(r8d, dword[rdx + 0x8e1 * 4]);
                        shl(r8, 32);
                        mov(r11d, dword[rdx + 0x8e2 * 4]);
                        or_(r8, r11);
                        mov(r11d, dword[rdx + 0x8e0 * 4]);
                        mov(dword[r10 + 0], eax);
                        mov(qword[r10 + 8], r8);
                        test(eax, 1);
                        jz(dyn_cbb_chg_disabled, T_NEAR);
                        mov(qword[r9 + 0], r8);
                        mov(dword[r9 + 8], r11d);
                        mov(word[r9 + 12], 0x0101);
                        jmp(dyn_cbb_chg_write, T_NEAR);

                        L(dyn_cbb_chg_disabled);
                        mov(qword[r9 + 0], 0);
                        mov(dword[r9 + 8], 0);
                        mov(word[r9 + 12], 0x0100);

                        L(dyn_cbb_chg_write);
                        mov(r8d, dword[st + offsetof(State, scratch_y)]);
                        shl(r8d, 28);
                        or_(r11d, r8d);
                        mov(dword[r10 + 4], r11d);
                        mov(dword[rdx + rcx * 4], eax);
                        mov(r10, qword[st + offsetof(State, fast_ctx)]);
                        mov(r10, qword[r10 + offsetof(FastSkipContext, shadow)]);
                        mov(dword[r10 + rcx * 4], eax);
                        jmp(done_emit, T_NEAR);

                        L(try_dyn_compute_upload);
                        Xbyak::Label try_dyn_compute_upload_only;
                        cmp(ecx, 0x585);
                        jne(try_dyn_compute_upload_only, T_NEAR);
                        cmp(byte[st + offsetof(State, fast_instance_loop)], 0);
                        je(slow_emit, T_NEAR);
                        cmp(dword[rdx + rcx * 4], eax);
                        jne(slow_emit, T_NEAR);
                        mov(r9, qword[r10 + offsetof(FastSkipContext, shadow)]);
                        test(r9, r9);
                        jz(slow_emit, T_NEAR);
                        cmp(dword[r9 + rcx * 4], eax);
                        je(done_emit, T_NEAR);
                        jmp(slow_emit, T_NEAR);

                        L(try_dyn_compute_upload_only);
                        cmp(ecx, 0x6d);
                        jne(slow_emit, T_NEAR);
                        mov(r8, qword[st + offsetof(State, fast_upload_words)]);
                        test(r8, r8);
                        jz(slow_emit, T_NEAR);
                        test(byte[rdx + 0x6c * 4], 1);
                        jz(slow_emit, T_NEAR);
                        cmp(dword[rdx + 0x61 * 4], 1);
                        jne(slow_emit, T_NEAR);
                        mov(r9, qword[r10 + offsetof(FastSkipContext, upload_count)]);
                        mov(r11d, dword[r9]);
                        cmp(r11d, dword[r10 + offsetof(FastSkipContext, upload_max)]);
                        jae(slow_emit, T_NEAR);
                        mov(dword[rdx + 0x6d * 4], eax);
                        mov(dword[r8 + r11 * 4], eax);
                        add(r11d, 1);
                        mov(dword[r9], r11d);
                        mov(qword[st + offsetof(State, fast_state_writes)], 0);
                        jmp(done_emit, T_NEAR);

                        L(slow_emit);
                        mov(arg2.cvt32(), eax);
                        mov(arg1.cvt32(), ecx);
                        mov(arg0, st);
                        call(ptr[st + offsetof(State, emit)]);
                        test(al, al);
                        jz(fail_emit, T_NEAR);
                        mov(params_reg, qword[st + offsetof(State, params)]);
                        L(done_emit);
                        mov(eax, dword[st + offsetof(State, increment)]);
                        add(dword[st + offsetof(State, method)], eax);
                    }
                }
            }
            // An END in the previous instruction ends the macro after this one.
            if (after_end[pc]) {
                cmp(byte[st + offsetof(State, end_next)], 0);
                jne(success, T_NEAR);
            }
            if (flow) {
                cmp(byte[st + offsetof(State, stopped)], 0);
                jne(success, T_NEAR);
            }
            if (d.end) {
                if (flow) {
                    mov(al, byte[st + offsetof(State, cancel_end)]);
                    xor_(al, 1);
                    mov(byte[st + offsetof(State, end_next)], al);
                } else {
                    mov(byte[st + offsetof(State, end_next)], 1);
                }
            }
            if (loop_end[pc]) {
                Xbyak::Label no_loop;
                mov(eax, dword[st + offsetof(State, loop_count)]);
                test(eax, eax);
                jz(no_loop);
                cmp(dword[st + offsetof(State, loop_end)], pc);
                jne(no_loop);
                dec(dword[st + offsetof(State, loop_count)]);
                mov(eax, dword[st + offsetof(State, loop_start)]);
                inc(eax);
                jmp(dispatch, T_NEAR);
                L(no_loop);
            }
            if (flow) {
                mov(eax, dword[st + offsetof(State, next_pc)]);
                if (pc + 1 < count) {
                    cmp(eax, pc + 1);
                    jne(dispatch, T_NEAR);
                    if (!falls_through) {
                        jmp(labels[pc + 1], T_NEAR);
                    }
                } else {
                    jmp(dispatch, T_NEAR);
                }
            } else if (pc + 1 < count) {
                if (!falls_through) {
                    jmp(labels[pc + 1], T_NEAR);
                }
            } else {
                if (trace_pc) {
                    mov(eax, count);
                }
                jmp(fail_outside, T_NEAR);
            }
        }

        void Output(const Xbyak::Reg32& dst, const Decoded& d, Word selector) {
            switch (selector) {
            case 1: mov(dst, r14d); return;
            case 2: mov(dst, r15d); return;
            case 3: mov(dst, r12d); return;
            case 4: mov(dst, r13d); return;
            case 5: mov(dst, d.imm[0]); return;
            case 6: mov(dst, d.imm[1]); return;
            case 8: mov(dst, d.imm[0] >> 12); return;
            case 9: mov(dst, d.imm[1] >> 12); return;
            case 10: mov(dst, (d.imm[0] << 16) | d.imm[1]); return;
            default: jmp(fail_output, T_NEAR); return;
            }
        }

        // ecx = x, edx = y; leaves the value in eax.
        void Compare(Word op) {
            cmp(ecx, edx);
            switch (op) {
            case 17: case 25: setl(al); break;
            case 18: case 26: setb(al); break;
            case 19: case 27: setle(al); break;
            case 20: case 28: setbe(al); break;
            default: sete(al); break;
            }
            movzx(eax, al);
        }

        void Lane(Word pc, const Decoded& d, Word lane) {
            const Word imm = d.imm[lane];
            const Word op = d.op[lane];
            switch (op) {
            case 0:
                mov(eax, ecx);
                add(eax, edx);
                setc(r8b);
                movzx(r8d, r8b);
                mov(dword[st + offsetof(State, carry)], r8d);
                return;
            case 1:
                lea(eax, ptr[rcx + rdx]);
                add(eax, dword[st + offsetof(State, carry)]);
                return;
            case 2:
                mov(eax, ecx);
                sub(eax, edx);
                setc(r8b);
                movzx(r8d, r8b);
                mov(dword[st + offsetof(State, carry)], r8d);
                return;
            case 3:
                mov(eax, ecx);
                sub(eax, edx);
                sub(eax, dword[st + offsetof(State, carry)]);
                return;
            case 4:
                movsxd(rax, ecx);
                movsxd(rdx, edx);
                imul(rax, rdx);
                mov(rcx, rax);
                shr(rcx, 32);
                mov(dword[st + offsetof(State, carry)], ecx);
                return;
            case 6:
                mov(eax, ecx);
                mov(edx, edx);
                imul(rax, rdx);
                mov(rcx, rax);
                shr(rcx, 32);
                mov(dword[st + offsetof(State, carry)], ecx);
                return;
            case 5:
                mov(eax, dword[st + offsetof(State, carry)]);
                return;
            case 7:
                cmp(ecx, 0x1000);
                jne(fail_extended, T_NEAR);
                xor_(eax, eax);
                return;
            case 8: {
                Xbyak::Label zero, done;
                test(ecx, ecx);
                jz(zero);
                bsr(eax, ecx);
                xor_(eax, 31);
                jmp(done);
                L(zero);
                mov(eax, 32);
                L(done);
                return;
            }
            case 9:
                mov(eax, ecx);
                mov(ecx, edx);
                and_(ecx, 31);
                shl(eax, cl);
                return;
            case 10:
                mov(eax, ecx);
                mov(ecx, edx);
                and_(ecx, 31);
                shr(eax, cl);
                return;
            case 11:
                mov(eax, ecx);
                mov(ecx, edx);
                and_(ecx, 31);
                sar(eax, cl);
                return;
            case 12: mov(eax, ecx); and_(eax, edx); return;
            case 13: mov(eax, ecx); and_(eax, edx); not_(eax); return;
            case 14: mov(eax, ecx); or_(eax, edx); return;
            case 15: mov(eax, ecx); xor_(eax, edx); return;
            case 16: {
                const Word dest = (imm >> 10) & 63, bit_count = (imm >> 5) & 31;
                const Word source = imm & 31;
                if (dest >= 32) {
                    jmp(fail_merge, T_NEAR);
                    return;
                }
                const Word bits_mask = (1U << bit_count) - 1;
                mov(eax, ecx);
                and_(eax, ~(bits_mask << dest));
                shr(edx, source);
                and_(edx, bits_mask);
                shl(edx, dest);
                or_(eax, edx);
                return;
            }
            case 17: case 18: case 19: case 20: case 21:
                Compare(op);
                neg(eax);
                return;
            case 22:
                lea(eax, ptr[rcx + rdx]);
                and_(eax, 0xffff);
                mov(arg1.cvt32(), eax);
                mov(arg0, st);
                call(ptr[st + offsetof(State, read)]);
                return;
            case 23: {
                if (imm < 2) {
                    jmp(fail_loop, T_NEAR);
                    return;
                }
                Xbyak::Label skip, done;
                cmp(dword[st + offsetof(State, loop_count)], 0);
                jne(fail_loop, T_NEAR);
                test(ecx, ecx);
                jz(skip);
                dec(ecx);
                mov(dword[st + offsetof(State, loop_count)], ecx);
                mov(dword[st + offsetof(State, loop_start)], pc);
                mov(dword[st + offsetof(State, loop_end)], pc + imm - 1);
                jmp(done);
                L(skip);
                mov(dword[st + offsetof(State, next_pc)], pc + imm);
                L(done);
                xor_(eax, eax);
                return;
            }
            case 24:
                mov(dword[st + offsetof(State, next_pc)], pc + (imm & 0x7fff));
                xor_(eax, eax);
                return;
            case 25: case 26: case 27: case 28: case 29: {
                Xbyak::Label not_taken;
                Compare(op);
                cmp(eax, (imm & 0x8000) ? 1 : 0);
                jne(not_taken);
                const auto offset = std::int32_t(imm << 19) >> 19;
                if (offset == -4096) {
                    mov(byte[st + offsetof(State, stopped)], 1);
                } else {
                    mov(dword[st + offsetof(State, next_pc)], Word(std::int32_t(pc) + offset));
                    mov(byte[st + offsetof(State, cancel_end)], (imm & 0x4000) ? 1 : 0);
                }
                L(not_taken);
                xor_(eax, eax);
                return;
            }
            case 30:
                cmp(ecx, 0xc00);
                jae(fail_dread, T_NEAR);
                mov(rax, qword[st + offsetof(State, dram)]);
                mov(eax, dword[rax + rcx * 4]);
                return;
            case 31:
                cmp(ecx, 0xc00);
                jae(fail_dwrite, T_NEAR);
                mov(rax, qword[st + offsetof(State, dram)]);
                mov(dword[rax + rcx * 4], edx);
                xor_(eax, eax);
                return;
            default:
                xor_(eax, eax);
                return;
            }
        }

        std::vector<Xbyak::Label> labels;
        std::vector<bool> loop_end, after_end;
        const bool trace_pc;
        Xbyak::Label table, dispatch, success, leave;
        Xbyak::Label fail_underflow, fail_source, fail_destination, fail_extended, fail_merge,
            fail_loop, fail_dread, fail_dwrite, fail_output, fail_emit, fail_outside, fail_steps;
    };

    struct Compiled {
        std::unique_ptr<Program> program;
        std::uint64_t generation{};
    };
    std::array<Compiled, 2> programs;
};

} // namespace Tegra
