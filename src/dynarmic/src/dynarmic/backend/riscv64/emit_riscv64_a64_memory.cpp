// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/* This file is part of the dynarmic project.
 * Copyright (c) 2024 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <biscuit/assembler.hpp>
#include <fmt/ostream.h>

#include "dynarmic/backend/riscv64/a32_jitstate.h"
#include "dynarmic/backend/riscv64/abi.h"
#include "dynarmic/backend/riscv64/emit_context.h"
#include "dynarmic/backend/riscv64/emit_riscv64.h"
#include "dynarmic/backend/riscv64/reg_alloc.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opcodes.h"

namespace Dynarmic::Backend::RV64 {

template<>
void EmitIR<IR::Opcode::A64ClearExclusive>(biscuit::Assembler&, EmitContext&, IR::Inst*) {
    ASSERT(false && "Unimplemented instruction");
}

template<>
void EmitIR<IR::Opcode::A64ReadMemory8>(biscuit::Assembler&, EmitContext&, IR::Inst*) {
    ASSERT(false && "Unimplemented instruction");
}

template<>
void EmitIR<IR::Opcode::A64ReadMemory16>(biscuit::Assembler&, EmitContext&, IR::Inst*) {
    ASSERT(false && "Unimplemented instruction");
}

template<>
void EmitIR<IR::Opcode::A64ReadMemory32>(biscuit::Assembler&, EmitContext&, IR::Inst*) {
    ASSERT(false && "Unimplemented instruction");
}

template<>
void EmitIR<IR::Opcode::A64ReadMemory64>(biscuit::Assembler&, EmitContext&, IR::Inst*) {
    ASSERT(false && "Unimplemented instruction");
}

template<>
void EmitIR<IR::Opcode::A64ReadMemory128>(biscuit::Assembler&, EmitContext&, IR::Inst*) {
    ASSERT(false && "Unimplemented instruction");
}

template<>
void EmitIR<IR::Opcode::A64ExclusiveReadMemory8>(biscuit::Assembler&, EmitContext&, IR::Inst*) {
    ASSERT(false && "Unimplemented instruction");
}

template<>
void EmitIR<IR::Opcode::A64ExclusiveReadMemory16>(biscuit::Assembler&, EmitContext&, IR::Inst*) {
    ASSERT(false && "Unimplemented instruction");
}

template<>
void EmitIR<IR::Opcode::A64ExclusiveReadMemory32>(biscuit::Assembler&, EmitContext&, IR::Inst*) {
    ASSERT(false && "Unimplemented instruction");
}

template<>
void EmitIR<IR::Opcode::A64ExclusiveReadMemory64>(biscuit::Assembler&, EmitContext&, IR::Inst*) {
    ASSERT(false && "Unimplemented instruction");
}

template<>
void EmitIR<IR::Opcode::A64ExclusiveReadMemory128>(biscuit::Assembler&, EmitContext&, IR::Inst*) {
    ASSERT(false && "Unimplemented instruction");
}

template<>
void EmitIR<IR::Opcode::A64WriteMemory8>(biscuit::Assembler&, EmitContext&, IR::Inst*) {
    ASSERT(false && "Unimplemented instruction");
}

template<>
void EmitIR<IR::Opcode::A64WriteMemory16>(biscuit::Assembler&, EmitContext&, IR::Inst*) {
    ASSERT(false && "Unimplemented instruction");
}

template<>
void EmitIR<IR::Opcode::A64WriteMemory32>(biscuit::Assembler&, EmitContext&, IR::Inst*) {
    ASSERT(false && "Unimplemented instruction");
}

template<>
void EmitIR<IR::Opcode::A64WriteMemory64>(biscuit::Assembler&, EmitContext&, IR::Inst*) {
    ASSERT(false && "Unimplemented instruction");
}

template<>
void EmitIR<IR::Opcode::A64WriteMemory128>(biscuit::Assembler&, EmitContext&, IR::Inst*) {
    ASSERT(false && "Unimplemented instruction");
}

template<>
void EmitIR<IR::Opcode::A64ExclusiveWriteMemory8>(biscuit::Assembler&, EmitContext&, IR::Inst*) {
    ASSERT(false && "Unimplemented instruction");
}

template<>
void EmitIR<IR::Opcode::A64ExclusiveWriteMemory16>(biscuit::Assembler&, EmitContext&, IR::Inst*) {
    ASSERT(false && "Unimplemented instruction");
}

template<>
void EmitIR<IR::Opcode::A64ExclusiveWriteMemory32>(biscuit::Assembler&, EmitContext&, IR::Inst*) {
    ASSERT(false && "Unimplemented instruction");
}

template<>
void EmitIR<IR::Opcode::A64ExclusiveWriteMemory64>(biscuit::Assembler&, EmitContext&, IR::Inst*) {
    ASSERT(false && "Unimplemented instruction");
}

template<>
void EmitIR<IR::Opcode::A64ExclusiveWriteMemory128>(biscuit::Assembler&, EmitContext&, IR::Inst*) {
    ASSERT(false && "Unimplemented instruction");
}

#define UNIMPLEMENTED_A64_ATOMIC(name)                                                                            \
    template<>                                                                                                    \
    void EmitIR<IR::Opcode::A64##name>(biscuit::Assembler&, EmitContext&, IR::Inst*) {                            \
        ASSERT(false && "Unimplemented instruction");                                                             \
    }
UNIMPLEMENTED_A64_ATOMIC(AtomicAdd8)
UNIMPLEMENTED_A64_ATOMIC(AtomicAdd16)
UNIMPLEMENTED_A64_ATOMIC(AtomicAdd32)
UNIMPLEMENTED_A64_ATOMIC(AtomicAdd64)
UNIMPLEMENTED_A64_ATOMIC(AtomicSwap8)
UNIMPLEMENTED_A64_ATOMIC(AtomicSwap16)
UNIMPLEMENTED_A64_ATOMIC(AtomicSwap32)
UNIMPLEMENTED_A64_ATOMIC(AtomicSwap64)
UNIMPLEMENTED_A64_ATOMIC(AtomicClear8)
UNIMPLEMENTED_A64_ATOMIC(AtomicClear16)
UNIMPLEMENTED_A64_ATOMIC(AtomicClear32)
UNIMPLEMENTED_A64_ATOMIC(AtomicClear64)
UNIMPLEMENTED_A64_ATOMIC(AtomicSet8)
UNIMPLEMENTED_A64_ATOMIC(AtomicSet16)
UNIMPLEMENTED_A64_ATOMIC(AtomicSet32)
UNIMPLEMENTED_A64_ATOMIC(AtomicSet64)
UNIMPLEMENTED_A64_ATOMIC(AtomicEor8)
UNIMPLEMENTED_A64_ATOMIC(AtomicEor16)
UNIMPLEMENTED_A64_ATOMIC(AtomicEor32)
UNIMPLEMENTED_A64_ATOMIC(AtomicEor64)
UNIMPLEMENTED_A64_ATOMIC(AtomicCompareAndSwap8)
UNIMPLEMENTED_A64_ATOMIC(AtomicCompareAndSwap16)
UNIMPLEMENTED_A64_ATOMIC(AtomicCompareAndSwap32)
UNIMPLEMENTED_A64_ATOMIC(AtomicCompareAndSwap64)
#undef UNIMPLEMENTED_A64_ATOMIC

}  // namespace Dynarmic::Backend::RV64
