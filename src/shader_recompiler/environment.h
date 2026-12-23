// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <cstdlib>
#include <array>
#include <optional>
#include <utility>
#include <vector>
#include "common/container/unordered_map.h"

#include "common/common_types.h"
#include "common/settings.h"
#include "shader_recompiler/program_header.h"
#include "shader_recompiler/shader_info.h"
#include "shader_recompiler/stage.h"
#include "shader_recompiler/frontend/ir/value.h"

namespace Shader::IR {
class Inst;
}

namespace Shader {

struct CbufWordKey {
    u32 index;
    u32 offset;
    constexpr bool operator==(const CbufWordKey& o) const noexcept {
        return index == o.index && offset == o.offset;
    }
};

struct CbufWordKeyHash {
    constexpr size_t operator()(const CbufWordKey& k) const noexcept {
        return (size_t(k.index) << 32) ^ k.offset;
    }
};

struct HandleKey {
    u32 index, offset, shift_left;
    u32 sec_index, sec_offset, sec_shift_left;
    u32 count;
    bool has_secondary;
    constexpr bool operator==(const HandleKey& o) const noexcept {
        return std::tie(index, offset, shift_left, sec_index, sec_offset, sec_shift_left, count, has_secondary)
            == std::tie(o.index, o.offset, o.shift_left, o.sec_index, o.sec_offset, o.sec_shift_left, o.count, o.has_secondary);
    }
};
struct HandleKeyHash {
    constexpr size_t operator()(const HandleKey& k) const noexcept {
        size_t h = (size_t(k.index) << 32) ^ k.offset;
        h ^= (size_t(k.shift_left) << 1);
        h ^= (size_t(k.sec_index) << 33) ^ (size_t(k.sec_offset) << 2);
        h ^= (size_t(k.sec_shift_left) << 3);
        h ^= (size_t(k.count) << 7);
        return h ^ (k.has_secondary ? 0x9e3779b97f4a7c15ULL : 0ULL);
    }
};

struct ConstBufferAddr {
    u32 index;
    u32 offset;
    u32 shift_left;
    u32 secondary_index;
    u32 secondary_offset;
    u32 secondary_shift_left;
    IR::U32 dynamic_offset;
    u32 count;
    bool has_secondary;
    u32 handle_program{~0U}; ///< index in Info::handle_programs for a handle computed per draw
};

class Environment {
public:
    virtual ~Environment() = default;

    [[nodiscard]] virtual u64 ReadInstruction(u32 address) = 0;

    [[nodiscard]] virtual u32 TranslateProgramAddress(u32 address) const { return address; }

    /// A Switch 2 native program lowered to Maxwell instructions. Its storage buffer pointers are
    /// raw 8-byte arguments in constant buffers, without the NVN descriptor layout.
    [[nodiscard]] virtual bool IsNativeProgram() const { return false; }

    /// [LICHII-DUSK] b128e8cf8: The Duskbloods' native loads through exactly one pointer loaded
    /// from memory index that buffer directly, instead of a run-time search over the bound
    /// buffers (cuts deferred lighting shader 52679ba2e5a1de57 from 5111 -> 2494 instructions).
    /// EDEN_NX2_DUSK_LOADED_REBASE=0 turns it off.
    [[nodiscard]] bool RebasesLoadedPointers() const {
        static const bool enabled = [] {
            const char* value = std::getenv("EDEN_NX2_DUSK_LOADED_REBASE");
            return value == nullptr || value[0] != '0';
        }();
        return enabled && IsNativeProgram() &&
               Settings::GetCurrentProgramID() == 0x0400D1D02399A000ULL;
    }

    /// Native programs: whether the 8-byte constant at (index, offset) is a mapped GPU address.
    /// Native argument tables mix pointers with scalars (sizes, strides).
    [[nodiscard]] virtual bool IsCbufStorageBufferPointer(u32, u32) { return true; }

    /// Native programs: whether the 8 bytes at `indirect` past the pointer at (index, offset) are
    /// a mapped GPU address (a pointer table the program loads its buffer pointer from).
    [[nodiscard]] virtual bool IsCbufIndirectStorageBufferPointer(u32, u32, u32) {
        return true;
    }

    /// Native programs: (index, offset) slots classified as non-pointers because they were null.
    [[nodiscard]] virtual std::vector<std::pair<u32, u32>> NullStoragePointerSlots() const {
        return {};
    }

    /// Native programs: the classified slots bound as storage buffer pointers, as the sorted keys
    /// of their classification (direct and pointer-table slots).
    [[nodiscard]] virtual std::vector<u64> MappedStoragePointerKeys() const {
        return {};
    }

    [[nodiscard]] virtual u32 ReadCbufValue(u32 cbuf_index, u32 cbuf_offset) = 0;

    [[nodiscard]] virtual TextureType ReadTextureType(u32 raw_handle) = 0;

    [[nodiscard]] virtual TexturePixelFormat ReadTexturePixelFormat(u32 raw_handle) = 0;

    [[nodiscard]] virtual bool IsTexturePixelFormatInteger(u32 raw_handle) = 0;

    [[nodiscard]] virtual u32 ReadViewportTransformState() = 0;

    [[nodiscard]] virtual u32 TextureBoundBuffer() const = 0;

    /// Whether TextureBoundBuffer() is the launch's bound-buffer register: false when a native
    /// program's lowering named the bank instead, nullopt when the environment doesn't know. By
    /// default a native program's environment doesn't know, and any other's is the register.
    [[nodiscard]] virtual std::optional<bool> TextureBoundBufferIsRegister() const {
        if (IsNativeProgram()) {
            return std::nullopt;
        }
        return true;
    }

    [[nodiscard]] virtual u32 LocalMemorySize() const = 0;

    /// Native compute local memory allocated at the top of its 24-bit address space.
    [[nodiscard]] virtual u32 LocalMemoryHighSize() { return 0; }

    /// [LICHII-DUSK] Ampere native programs keep their call stack at the top of the 16 MiB local
    /// memory window and grow it down beyond LocalMemorySize(). Ported from d3b2714e4 (v25 fold)
    /// for The Duskbloods' native graphics shaders (and native compute shaders without QMD high
    /// local memory).
    static constexpr u32 LOCAL_WINDOW_BYTES = 0x1000000;
    static constexpr u32 NATIVE_STACK_BYTES = 0x800;

    [[nodiscard]] bool UsesNativeLocalStack() const {
        return IsNativeProgram() && stage != Stage::Compute &&
               Settings::GetCurrentProgramID() == 0x0400D1D02399A000ULL;
    }

    [[nodiscard]] u32 LocalArraySize() const {
        return UsesNativeLocalStack() ? LocalMemorySize() + NATIVE_STACK_BYTES : LocalMemorySize();
    }

    [[nodiscard]] virtual u32 SharedMemorySize() const = 0;

    [[nodiscard]] virtual std::array<u32, 3> WorkgroupSize() const = 0;

    [[nodiscard]] virtual bool HasHLEMacroState() const = 0;

    [[nodiscard]] virtual bool HasNativeInstructions() const { return false; }

    [[nodiscard]] virtual std::optional<ReplaceConstant> GetReplaceConstBuffer(u32 bank,
                                                                               u32 offset) = 0;

    virtual void Dump(u64 pipeline_hash, u64 shader_hash) = 0;

    [[nodiscard]] const ProgramHeader& SPH() const noexcept {
        return sph;
    }

    [[nodiscard]] const std::array<u32, 8>& GpPassthroughMask() const noexcept {
        return gp_passthrough_mask;
    }

    [[nodiscard]] Stage ShaderStage() const noexcept {
        return stage;
    }

    [[nodiscard]] u32 StartAddress() const noexcept {
        return start_address;
    }

    [[nodiscard]] bool IsProprietaryDriver() const noexcept {
        return is_proprietary_driver;
    }

    /// Task and mesh programs: SET_MESH_SHADER_A, SET_MESH_SHADER_B and SET_MESH_INIT_SHADER.
    [[nodiscard]] const std::array<u32, 3>& MeshRegisters() const noexcept {
        return mesh_registers;
    }

    /// Mesh programs: the header of the pass-through geometry program bound with them, whose
    /// output map lists the per-primitive outputs.
    [[nodiscard]] const ProgramHeader& MeshPrimitiveHeader() const noexcept {
        return mesh_primitive_header;
    }

protected:
    ProgramHeader sph{};
    std::array<u32, 8> gp_passthrough_mask{};
    std::array<u32, 3> mesh_registers{};
    ProgramHeader mesh_primitive_header{};
    Stage stage{};
    u32 start_address{};
    bool is_proprietary_driver{};
public:
    ::Common::unordered_map<CbufWordKey, u32, CbufWordKeyHash> cbuf_word_cache;
    ::Common::unordered_map<HandleKey,  u32, HandleKeyHash> handle_cache;
    ::Common::unordered_map<const IR::Inst*, ConstBufferAddr> track_cache;
};

} // namespace Shader
