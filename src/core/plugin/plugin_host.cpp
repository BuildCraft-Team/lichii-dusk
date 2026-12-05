// SPDX-FileCopyrightText: Copyright 2026 Lichii-Dusk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "core/plugin/plugin_host.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "common/logging.h"
#include "common/scm_rev.h"
#include "core/memory.h"
#include "dynarmic/interface/A64/a64.h"

#ifdef _WIN32
#include "common/string_util.h"
#endif

namespace Core::Plugin {

namespace Detail {
const LichiiPlugin* g_plugin = nullptr;
}

namespace {

/// BRK #0x4c50 ("LP"): what the JIT executes at an armed hook. Guest memory keeps its own word.
constexpr u32 HookBrk = 0xD4200000u | (0x4c50u << 5);

// The plugin as this emulator sees it: its struct copied up to the size both sides know, fields
// the plugin's (older, shorter) struct does not have left null.
LichiiPlugin g_copy{};
void* g_library = nullptr;
std::once_flag g_load_once;

struct Hook {
    u32 expected;
    u64 cookie;
};

} // namespace

class InstructionHooks {
public:
    u64 process = 0; // the handle the plugin was given at module load
    std::unordered_map<u64, Hook> by_address;
    mutable std::atomic_bool warned_mismatch{false};
};

namespace {

struct ProcessEntry {
    std::shared_ptr<InstructionHooks> hooks; // published to the CPU callbacks once non-empty
    u64 last_base = 0;                      // modules load in rising order; a lower base = new run
};

std::mutex g_registry_mutex;
std::map<const Kernel::KProcess*, ProcessEntry> g_registry;

// Set while on_module_load runs on this thread: the only window hook_instruction accepts.
thread_local const Kernel::KProcess* t_registering = nullptr;
thread_local bool t_registering_64bit = false;

void HostLog(uint32_t level, const char* message) {
    if (message == nullptr) {
        return;
    }
    switch (level) {
    case LICHII_LOG_DEBUG:
        LOG_DEBUG(Plugin, "{}", message);
        break;
    case LICHII_LOG_WARNING:
        LOG_WARNING(Plugin, "{}", message);
        break;
    case LICHII_LOG_ERROR:
        LOG_ERROR(Plugin, "{}", message);
        break;
    default:
        LOG_INFO(Plugin, "{}", message);
        break;
    }
}

int32_t HostHookInstruction(uint64_t process, uint64_t address, uint32_t expected_word,
                            uint64_t cookie) {
    const auto* owner = reinterpret_cast<const Kernel::KProcess*>(process);
    if (t_registering == nullptr || owner != t_registering || !t_registering_64bit ||
        (address & 3) != 0) {
        return -1;
    }
    std::scoped_lock lock{g_registry_mutex};
    auto& entry = g_registry[owner];
    if (!entry.hooks) {
        entry.hooks = std::make_shared<InstructionHooks>();
        entry.hooks->process = process;
    }
    entry.hooks->by_address[address] = Hook{expected_word, cookie};
    return 0;
}

const LichiiHost g_host{
    .struct_size = sizeof(LichiiHost),
    .abi_major = LICHII_PLUGIN_ABI_MAJOR,
    .abi_minor = LICHII_PLUGIN_ABI_MINOR,
    .emulator_version = Common::g_build_fullname,
    .log = HostLog,
    .hook_instruction = HostHookInstruction,
};

void* OpenLibrary(const std::string& path, std::string& error) {
#ifdef _WIN32
    const std::wstring wide = Common::UTF8ToUTF16W(path);
    HMODULE module = LoadLibraryExW(wide.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (module == nullptr) {
        error = "LoadLibrary failed, error " + std::to_string(GetLastError());
    }
    return reinterpret_cast<void*>(module);
#else
    void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
        const char* why = dlerror();
        error = why ? why : "dlopen failed";
    }
    return handle;
#endif
}

void* FindSymbol(void* library, const char* name) {
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(library), name));
#else
    return dlsym(library, name);
#endif
}

void CloseLibrary(void* library) {
#ifdef _WIN32
    FreeLibrary(reinterpret_cast<HMODULE>(library));
#else
    dlclose(library);
#endif
}

void Load() {
    const char* value = std::getenv("EDEN_NX2_PLUGIN");
    if (value == nullptr || *value == '\0') {
        return; // the default: nothing loaded, nothing logged
    }
    const std::string path{value};
    std::string error;
    void* library = OpenLibrary(path, error);
    if (library == nullptr) {
        LOG_ERROR(Plugin, "Plugin: refused {}: {}", path, error);
        return;
    }
    const auto init = reinterpret_cast<LichiiPluginInitFn>(FindSymbol(library, LICHII_PLUGIN_INIT_SYMBOL));
    if (init == nullptr) {
        LOG_ERROR(Plugin, "Plugin: refused {}: no {} export", path, LICHII_PLUGIN_INIT_SYMBOL);
        CloseLibrary(library);
        return;
    }
    const LichiiPlugin* plugin = init(&g_host);
    if (plugin == nullptr) {
        LOG_ERROR(Plugin, "Plugin: refused {}: the plugin declined to load", path);
        CloseLibrary(library);
        return;
    }
    // Header fields first: they exist in every ABI version.
    if (plugin->struct_size < offsetof(LichiiPlugin, shutdown) ||
        plugin->abi_major != LICHII_PLUGIN_ABI_MAJOR) {
        LOG_ERROR(Plugin, "Plugin: refused {}: built for ABI {}.{}, this emulator has ABI {}.{}",
                  path, plugin->abi_major, plugin->abi_minor, LICHII_PLUGIN_ABI_MAJOR,
                  LICHII_PLUGIN_ABI_MINOR);
        CloseLibrary(library);
        return;
    }
    std::memcpy(&g_copy, plugin, std::min<size_t>(sizeof(LichiiPlugin), plugin->struct_size));
    g_copy.struct_size = sizeof(LichiiPlugin);
    g_library = library;
    std::string hooks;
    const auto add = [&hooks](bool present, const char* name) {
        if (present) {
            hooks += hooks.empty() ? name : std::string{", "} + name;
        }
    };
    add(g_copy.on_module_load != nullptr, "module");
    add(g_copy.on_instruction != nullptr, "instruction");
    add(g_copy.on_socket != nullptr, "socket");
    LOG_INFO(Plugin, "Plugin: loaded {} {} from {} (ABI {}.{}, emulator ABI {}.{}; hooks: {})",
             g_copy.name ? g_copy.name : "?", g_copy.version ? g_copy.version : "?", path,
             plugin->abi_major, plugin->abi_minor, LICHII_PLUGIN_ABI_MAJOR, LICHII_PLUGIN_ABI_MINOR,
             hooks.empty() ? "none" : hooks);
    Detail::g_plugin = &g_copy;
}

// ---- LichiiCpu over dynarmic ----

struct CpuContext {
    Dynarmic::A64::Jit& jit;
    Core::Memory::Memory& memory;
    u64 ticks;
};

CpuContext& Ctx(void* opaque) {
    return *static_cast<CpuContext*>(opaque);
}

const LichiiCpu MakeCpu(CpuContext& context) {
    return LichiiCpu{
        .struct_size = sizeof(LichiiCpu),
        .opaque = &context,
        .get_x = [](void* o, uint32_t i) -> uint64_t { return i < 31 ? Ctx(o).jit.GetRegister(i) : 0; },
        .set_x = [](void* o, uint32_t i, uint64_t v) { if (i < 31) Ctx(o).jit.SetRegister(i, v); },
        .get_sp = [](void* o) -> uint64_t { return Ctx(o).jit.GetSP(); },
        .set_sp = [](void* o, uint64_t v) { Ctx(o).jit.SetSP(v); },
        .get_pc = [](void* o) -> uint64_t { return Ctx(o).jit.GetPC(); },
        .set_pc = [](void* o, uint64_t v) { Ctx(o).jit.SetPC(v); },
        .get_v =
            [](void* o, uint32_t i, uint64_t out[2]) {
                const auto v = i < 32 ? Ctx(o).jit.GetVector(i) : Dynarmic::A64::Vector{};
                out[0] = v[0];
                out[1] = v[1];
            },
        .set_v =
            [](void* o, uint32_t i, const uint64_t value[2]) {
                if (i < 32) Ctx(o).jit.SetVector(i, Dynarmic::A64::Vector{value[0], value[1]});
            },
        .read =
            [](void* o, uint64_t address, void* out, uint64_t size) -> int32_t {
                auto& memory = Ctx(o).memory;
                if (size != 0 && !memory.IsValidVirtualAddressRange(address, size)) return -1;
                return memory.ReadBlock(address, out, size) ? 0 : -1;
            },
        .write =
            [](void* o, uint64_t address, const void* data, uint64_t size) -> int32_t {
                auto& memory = Ctx(o).memory;
                if (size != 0 && !memory.IsValidVirtualAddressRange(address, size)) return -1;
                return memory.WriteBlock(address, data, size) ? 0 : -1;
            },
        .ticks = [](void* o) -> uint64_t { return Ctx(o).ticks; },
    };
}

} // namespace

void LoadFromEnvironment() {
    std::call_once(g_load_once, Load);
}

void Unload() {
    if (!Loaded()) {
        return;
    }
    if (g_copy.shutdown) {
        g_copy.shutdown();
    }
    Detail::g_plugin = nullptr;
    // The library stays mapped: guest threads or sockets may still be inside a hook at exit.
}

void OnModuleLoaded(Kernel::KProcess& process, u64 program_id, std::string_view name,
                    std::span<const u8> build_id, u64 base, u64 size, bool is_64bit) {
    if (!Loaded() || g_copy.on_module_load == nullptr) {
        return;
    }
    {
        // A module below the last one of this process: the process (address) was reused by a new
        // run, so the old run's hooks go.
        std::scoped_lock lock{g_registry_mutex};
        auto& entry = g_registry[&process];
        if (base <= entry.last_base) {
            entry.hooks.reset();
        }
        entry.last_base = base;
    }
    const std::string name_copy{name};
    LichiiModule module{};
    module.struct_size = sizeof(LichiiModule);
    module.process = reinterpret_cast<uint64_t>(&process);
    module.program_id = program_id;
    module.name = name_copy.c_str();
    std::memcpy(module.build_id, build_id.data(), std::min<size_t>(build_id.size(), sizeof(module.build_id)));
    module.base = base;
    module.size = size;
    module.is_64bit = is_64bit ? 1 : 0;
    t_registering = &process;
    t_registering_64bit = is_64bit;
    g_copy.on_module_load(&module);
    t_registering = nullptr;
}

std::shared_ptr<const InstructionHooks> HooksFor(const Kernel::KProcess* process) {
    if (!Loaded() || g_copy.on_instruction == nullptr) {
        return nullptr;
    }
    std::scoped_lock lock{g_registry_mutex};
    const auto it = g_registry.find(process);
    if (it == g_registry.end() || !it->second.hooks || it->second.hooks->by_address.empty()) {
        return nullptr;
    }
    return it->second.hooks;
}

u32 InstructionFor(const InstructionHooks& hooks, u64 vaddr, u32 instruction) {
    const auto it = hooks.by_address.find(vaddr);
    if (it == hooks.by_address.end()) {
        return instruction;
    }
    if (instruction != it->second.expected) {
        if (!hooks.warned_mismatch.exchange(true)) {
            LOG_WARNING(Plugin,
                        "Plugin: instruction hook at {:#x} not armed: the guest has {:#010x}, the "
                        "plugin expected {:#010x} (logged once)",
                        vaddr, instruction, it->second.expected);
        }
        return instruction;
    }
    return HookBrk;
}

bool OnBreakpoint(const InstructionHooks& hooks, u64 pc, Dynarmic::A64::Jit& jit,
                  Core::Memory::Memory& memory, u64 ticks) {
    const auto it = hooks.by_address.find(pc);
    if (it == hooks.by_address.end() || memory.Read32(pc) != it->second.expected) {
        return false; // not ours (or the guest rewrote the word): a normal breakpoint
    }
    CpuContext context{jit, memory, ticks};
    const LichiiCpu cpu = MakeCpu(context);
    return g_copy.on_instruction(&cpu, hooks.process, pc, it->second.cookie) == LICHII_INSTRUCTION_HANDLED;
}

int OnSocket(LichiiSocketEvent& event) {
    if (g_copy.on_socket == nullptr) {
        return LICHII_SOCKET_CONTINUE;
    }
    event.struct_size = sizeof(LichiiSocketEvent);
    return g_copy.on_socket(&event);
}

} // namespace Core::Plugin
