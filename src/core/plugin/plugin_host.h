// SPDX-FileCopyrightText: Copyright 2026 Lichii-Dusk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The emulator side of the plugin ABI (lichii_plugin.h): loads the DLL named by EDEN_NX2_PLUGIN
// and forwards the four hook points to it. With no plugin loaded every entry point below is one
// branch on Loaded() and returns at once.

#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "common/common_types.h"
#include "core/plugin/lichii_plugin.h"

namespace Kernel {
class KProcess;
}
namespace Core::Memory {
class Memory;
}
namespace Dynarmic::A64 {
class Jit;
}

namespace Core::Plugin {

namespace Detail {
extern std::atomic<const LichiiPlugin*> g_plugin; // null unless a plugin is active

/// Validates and canonicalizes a candidate plugin path (absolute local regular file only).
bool ValidatePluginPath(const std::filesystem::path& raw_path,
                        std::filesystem::path& out_canonical, std::string& error);

/// Validates a plugin-returned LichiiPlugin struct (checking struct_size before any other field).
bool ValidatePluginStruct(const LichiiPlugin* plugin, LichiiPlugin& out_copy, std::string& error);
} // namespace Detail

/// True when a plugin is loaded. The only check on every hook path.
inline bool Loaded() {
    return Detail::g_plugin.load(std::memory_order_acquire) != nullptr;
}

/// Reads EDEN_NX2_PLUGIN once and loads the plugin (or logs why not). Safe to call again.
void LoadFromEnvironment();

/// Calls the plugin's shutdown and unloads it (process exit).
void Unload();

/// Hook 2: a module was mapped into `process`.
void OnModuleLoaded(Kernel::KProcess& process, u64 program_id, std::string_view name,
                    std::span<const u8> build_id, u64 base, u64 size, bool is_64bit);

/// Hook 3: the instruction hooks the plugin registered for one process.
class InstructionHooks;

/// The hooks of `process`, or null (no plugin / nothing registered). Cache the result per CPU
/// callback object: all modules are loaded before the process runs its first instruction.
std::shared_ptr<const InstructionHooks> HooksFor(const Kernel::KProcess* process);

/// The word the JIT should see at `vaddr`: a BRK where a hook is armed, else `instruction`.
u32 InstructionFor(const InstructionHooks& hooks, u64 vaddr, u32 instruction);

/// A BRK at `pc`: runs the plugin when `pc` is one of its hooks. False = not ours.
bool OnBreakpoint(const InstructionHooks& hooks, u64 pc, Dynarmic::A64::Jit& jit,
                  Core::Memory::Memory& memory, u64 ticks);

/// Hook 4: `event` is filled by the caller (op, socket, is_stream, address); returns the
/// LichiiSocketResult. Only call when Loaded().
int OnSocket(LichiiSocketEvent& event);

} // namespace Core::Plugin
