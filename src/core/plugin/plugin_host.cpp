// SPDX-FileCopyrightText: Copyright 2026 Lichii-Dusk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "core/plugin/plugin_host.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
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
std::atomic<const LichiiPlugin*> g_plugin{nullptr};

namespace {
#ifdef _WIN32
bool IsSlash(wchar_t c) noexcept {
    return c == L'\\' || c == L'/';
}

bool IsAsciiDriveLetter(wchar_t c) noexcept {
    return (c >= L'A' && c <= L'Z') || (c >= L'a' && c <= L'z');
}

bool HasWindowsLocalDrivePrefix(std::wstring_view path) noexcept {
    return path.size() >= 3 && IsAsciiDriveLetter(path[0]) && path[1] == L':' && IsSlash(path[2]);
}

bool HasWindowsUncOrDevicePrefix(std::wstring_view path) noexcept {
    // Rejects \\server\share, //server/share, \\.\device, \\?\UNC\..., \\?\Volume{...}, etc.
    return path.size() >= 2 && IsSlash(path[0]) && IsSlash(path[1]);
}
#endif
} // namespace

bool ValidatePluginPath(const std::filesystem::path& raw_path,
                        std::filesystem::path& out_canonical, std::string& error) {
    if (raw_path.empty()) {
        error = "empty plugin path";
        return false;
    }
#ifdef _WIN32
    const std::wstring raw = raw_path.native();
    if (HasWindowsUncOrDevicePrefix(raw)) {
        error = "UNC, network, and device paths are not allowed";
        return false;
    }
    if (!HasWindowsLocalDrivePrefix(raw)) {
        error = "plugin path must be an absolute local drive path";
        return false;
    }
    const DWORD full_len = GetFullPathNameW(raw.c_str(), 0, nullptr, nullptr);
    if (full_len == 0) {
        error = "GetFullPathNameW failed, error " + std::to_string(GetLastError());
        return false;
    }
    std::wstring full(full_len, L'\0');
    const DWORD written = GetFullPathNameW(raw.c_str(), full_len, full.data(), nullptr);
    if (written == 0 || written >= full_len) {
        error = "GetFullPathNameW failed, error " + std::to_string(GetLastError());
        return false;
    }
    full.resize(written);
    if (HasWindowsUncOrDevicePrefix(full) || !HasWindowsLocalDrivePrefix(full)) {
        error = "canonical plugin path must be a local drive path";
        return false;
    }
    std::error_code ec;
    std::filesystem::path canonical_path = std::filesystem::canonical(std::filesystem::path{full}, ec);
    if (ec) {
        error = "plugin path does not exist or cannot be canonicalized: " + ec.message();
        return false;
    }
    std::wstring canonical_str = canonical_path.native();
    if (canonical_str.size() >= 7 && canonical_str.starts_with(L"\\\\?\\") &&
        HasWindowsLocalDrivePrefix(std::wstring_view{canonical_str}.substr(4))) {
        canonical_str.erase(0, 4);
        canonical_path = std::filesystem::path{canonical_str};
    }
    if (HasWindowsUncOrDevicePrefix(canonical_str) || !HasWindowsLocalDrivePrefix(canonical_str)) {
        error = "resolved plugin path must be a local drive path";
        return false;
    }
    if (!std::filesystem::is_regular_file(canonical_path, ec) || ec) {
        error = "plugin path is not a regular file";
        return false;
    }
    out_canonical = std::move(canonical_path);
    return true;
#else
    const std::string raw = raw_path.native();
    if (raw.size() >= 2 && raw[0] == '/' && raw[1] == '/') {
        error = "network/UNC-style paths are not allowed";
        return false;
    }
    if (!raw_path.is_absolute()) {
        error = "plugin path must be absolute";
        return false;
    }
    char* resolved = ::realpath(raw.c_str(), nullptr);
    if (resolved == nullptr) {
        error = std::string{"realpath failed: "} + std::strerror(errno);
        return false;
    }
    std::filesystem::path canonical_path{resolved};
    std::free(resolved);
    const std::string canonical_str = canonical_path.native();
    if (canonical_str.empty() || !canonical_path.is_absolute() ||
        (canonical_str.size() >= 2 && canonical_str[0] == '/' && canonical_str[1] == '/')) {
        error = "resolved plugin path must be a local absolute path";
        return false;
    }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(canonical_path, ec) || ec) {
        error = "plugin path is not a regular file";
        return false;
    }
    out_canonical = std::move(canonical_path);
    return true;
#endif
}

bool ValidatePluginStruct(const LichiiPlugin* plugin, LichiiPlugin& out_copy, std::string& error) {
    if (plugin == nullptr) {
        error = "the plugin declined to load";
        return false;
    }
    // Validate struct_size BEFORE reading abi_major, abi_minor, or any other field.
    constexpr size_t kMinStructSize = offsetof(LichiiPlugin, shutdown);
    if (plugin->struct_size < kMinStructSize) {
        error = "struct_size " + std::to_string(plugin->struct_size) +
                " is smaller than minimum " + std::to_string(kMinStructSize);
        return false;
    }
    if (plugin->abi_major != LICHII_PLUGIN_ABI_MAJOR) {
        error = "built for ABI " + std::to_string(plugin->abi_major) + "." +
                std::to_string(plugin->abi_minor) + ", this emulator has ABI " +
                std::to_string(LICHII_PLUGIN_ABI_MAJOR) + "." +
                std::to_string(LICHII_PLUGIN_ABI_MINOR);
        return false;
    }
    LichiiPlugin copy{};
    const size_t copy_size = std::min<size_t>(sizeof(LichiiPlugin), plugin->struct_size);
    std::memcpy(&copy, plugin, copy_size);
    if (copy_size < offsetof(LichiiPlugin, shutdown) + sizeof(copy.shutdown)) {
        copy.shutdown = nullptr;
    }
    if (copy_size < offsetof(LichiiPlugin, on_module_load) + sizeof(copy.on_module_load)) {
        copy.on_module_load = nullptr;
    }
    if (copy_size < offsetof(LichiiPlugin, on_instruction) + sizeof(copy.on_instruction)) {
        copy.on_instruction = nullptr;
    }
    if (copy_size < offsetof(LichiiPlugin, on_socket) + sizeof(copy.on_socket)) {
        copy.on_socket = nullptr;
    }
    copy.struct_size = sizeof(LichiiPlugin);
    out_copy = copy;
    return true;
}

} // namespace Detail

namespace {

/// BRK #0x4c50 ("LP"): what the JIT executes at an armed hook. Guest memory keeps its own word.
constexpr u32 HookBrk = 0xD4200000u | (0x4c50u << 5);

// The plugin as this emulator sees it: its struct copied up to the size both sides know, fields
// the plugin's (older, shorter) struct does not have left null.
LichiiPlugin g_copy{};
void* g_library = nullptr;
std::once_flag g_load_once;

// Shutdown synchronization: prevents callbacks from racing with Unload().
// Callbacks acquire a CallbackGuard (refcount) before invoking plugin pointers; Unload() sets
// g_shutting_down, clears g_plugin, waits until g_active_callbacks reaches 0, and only then runs
// plugin shutdown and unloads the library.
std::mutex g_lifecycle_mutex;
std::mutex g_shutdown_mutex;
std::condition_variable g_shutdown_cv;
std::atomic<bool> g_shutting_down{false};
std::atomic<u64> g_active_callbacks{0};

class CallbackGuard {
public:
    CallbackGuard() noexcept {
        if (Detail::g_plugin.load(std::memory_order_acquire) == nullptr ||
            g_shutting_down.load(std::memory_order_acquire)) {
            return;
        }
        g_active_callbacks.fetch_add(1, std::memory_order_seq_cst);
        if (g_shutting_down.load(std::memory_order_seq_cst) ||
            Detail::g_plugin.load(std::memory_order_acquire) == nullptr) {
            Release();
            return;
        }
        m_active = true;
    }

    ~CallbackGuard() {
        if (m_active) {
            Release();
        }
    }

    CallbackGuard(const CallbackGuard&) = delete;
    CallbackGuard& operator=(const CallbackGuard&) = delete;

    explicit operator bool() const noexcept {
        return m_active;
    }

private:
    static void Release() noexcept {
        if (g_active_callbacks.fetch_sub(1, std::memory_order_seq_cst) == 1) {
            if (g_shutting_down.load(std::memory_order_seq_cst)) {
                std::scoped_lock lock{g_shutdown_mutex};
                g_shutdown_cv.notify_all();
            }
        }
    }

    bool m_active = false;
};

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

std::string PathToUtf8(const std::filesystem::path& path) {
#ifdef _WIN32
    return Common::UTF16ToUTF8(path.wstring());
#else
    return path.string();
#endif
}

std::optional<std::filesystem::path> ReadPluginEnvPath() {
#ifdef _WIN32
    const DWORD needed = GetEnvironmentVariableW(L"EDEN_NX2_PLUGIN", nullptr, 0);
    if (needed == 0) {
        return std::nullopt;
    }
    std::wstring buf(needed, L'\0');
    const DWORD written = GetEnvironmentVariableW(L"EDEN_NX2_PLUGIN", buf.data(), needed);
    if (written == 0 || written >= needed) {
        return std::nullopt;
    }
    buf.resize(written);
    if (buf.empty()) {
        return std::nullopt;
    }
    return std::filesystem::path{std::move(buf)};
#else
    const char* value = std::getenv("EDEN_NX2_PLUGIN");
    if (value == nullptr || *value == '\0') {
        return std::nullopt;
    }
    return std::filesystem::path{value};
#endif
}

void* OpenLibrary(const std::filesystem::path& path, std::string& error) {
#ifdef _WIN32
    HMODULE module = LoadLibraryExW(path.c_str(), nullptr,
                                    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (module == nullptr) {
        error = "LoadLibraryExW failed, error " + std::to_string(GetLastError());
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
    const auto raw_path = ReadPluginEnvPath();
    if (!raw_path.has_value()) {
        return; // the default: nothing loaded, nothing logged
    }
    std::filesystem::path canonical_path;
    std::string error;
    if (!Detail::ValidatePluginPath(*raw_path, canonical_path, error)) {
        LOG_ERROR(Plugin, "Plugin: refused {}: {}", PathToUtf8(*raw_path), error);
        return;
    }
    const std::string path_utf8 = PathToUtf8(canonical_path);
    void* library = OpenLibrary(canonical_path, error);
    if (library == nullptr) {
        LOG_ERROR(Plugin, "Plugin: refused {}: {}", path_utf8, error);
        return;
    }
    const auto init =
        reinterpret_cast<LichiiPluginInitFn>(FindSymbol(library, LICHII_PLUGIN_INIT_SYMBOL));
    if (init == nullptr) {
        LOG_ERROR(Plugin, "Plugin: refused {}: no {} export", path_utf8, LICHII_PLUGIN_INIT_SYMBOL);
        CloseLibrary(library);
        return;
    }
    const LichiiPlugin* plugin = init(&g_host);
    LichiiPlugin validated{};
    if (!Detail::ValidatePluginStruct(plugin, validated, error)) {
        LOG_ERROR(Plugin, "Plugin: refused {}: {}", path_utf8, error);
        CloseLibrary(library);
        return;
    }
    std::string hooks;
    const auto add = [&hooks](bool present, const char* name) {
        if (present) {
            hooks += hooks.empty() ? name : std::string{", "} + name;
        }
    };
    add(validated.on_module_load != nullptr, "module");
    add(validated.on_instruction != nullptr, "instruction");
    add(validated.on_socket != nullptr, "socket");
    LOG_INFO(Plugin, "Plugin: loaded {} {} from {} (ABI {}.{}, emulator ABI {}.{}; hooks: {})",
             validated.name ? validated.name : "?", validated.version ? validated.version : "?",
             path_utf8, validated.abi_major, validated.abi_minor, LICHII_PLUGIN_ABI_MAJOR,
             LICHII_PLUGIN_ABI_MINOR, hooks.empty() ? "none" : hooks);
    {
        std::scoped_lock lifecycle_lock{g_lifecycle_mutex};
        g_copy = validated;
        g_library = library;
        g_shutting_down.store(false, std::memory_order_release);
        Detail::g_plugin.store(&g_copy, std::memory_order_release);
    }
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
    std::scoped_lock lifecycle_lock{g_lifecycle_mutex};
    if (Detail::g_plugin.load(std::memory_order_acquire) == nullptr) {
        return;
    }
    g_shutting_down.store(true, std::memory_order_seq_cst);
    Detail::g_plugin.store(nullptr, std::memory_order_release);
    {
        std::unique_lock lock{g_shutdown_mutex};
        g_shutdown_cv.wait(lock, [] {
            return g_active_callbacks.load(std::memory_order_seq_cst) == 0;
        });
    }
    if (g_copy.shutdown != nullptr) {
        g_copy.shutdown();
    }
    {
        std::scoped_lock lock{g_registry_mutex};
        g_registry.clear();
    }
    g_copy = {};
    if (g_library != nullptr) {
        CloseLibrary(g_library);
        g_library = nullptr;
    }
}

void OnModuleLoaded(Kernel::KProcess& process, u64 program_id, std::string_view name,
                    std::span<const u8> build_id, u64 base, u64 size, bool is_64bit) {
    CallbackGuard guard;
    if (!guard || g_copy.on_module_load == nullptr) {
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
    std::memcpy(module.build_id, build_id.data(),
                std::min<size_t>(build_id.size(), sizeof(module.build_id)));
    module.base = base;
    module.size = size;
    module.is_64bit = is_64bit ? 1 : 0;
    t_registering = &process;
    t_registering_64bit = is_64bit;
    g_copy.on_module_load(&module);
    t_registering = nullptr;
}

std::shared_ptr<const InstructionHooks> HooksFor(const Kernel::KProcess* process) {
    CallbackGuard guard;
    if (!guard || g_copy.on_instruction == nullptr) {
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
    CallbackGuard guard;
    if (!guard || g_copy.on_instruction == nullptr) {
        return false;
    }
    const auto it = hooks.by_address.find(pc);
    if (it == hooks.by_address.end() || memory.Read32(pc) != it->second.expected) {
        return false; // not ours (or the guest rewrote the word): a normal breakpoint
    }
    CpuContext context{jit, memory, ticks};
    const LichiiCpu cpu = MakeCpu(context);
    return g_copy.on_instruction(&cpu, hooks.process, pc, it->second.cookie) ==
           LICHII_INSTRUCTION_HANDLED;
}

int OnSocket(LichiiSocketEvent& event) {
    CallbackGuard guard;
    if (!guard || g_copy.on_socket == nullptr) {
        return LICHII_SOCKET_CONTINUE;
    }
    event.struct_size = sizeof(LichiiSocketEvent);
    return g_copy.on_socket(&event);
}

} // namespace Core::Plugin
