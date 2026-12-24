// SPDX-FileCopyrightText: Copyright 2026 Lichii-Dusk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Standalone unit test for Core::Plugin security and ABI validation + nx2_switches.h filtering.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

#include "common/scm_rev.h"
#include "common/string_util.h"
#include "core/plugin/plugin_host.h"
#include "lichii/nx2_switches.h"

namespace Common {
const char g_build_fullname[] = "lichii-plugin-test";

#ifdef _WIN32
std::string UTF16ToUTF8(std::wstring_view input) {
    if (input.empty()) {
        return {};
    }
    const int size = WideCharToMultiByte(CP_UTF8, 0, input.data(), static_cast<int>(input.size()),
                                         nullptr, 0, nullptr, nullptr);
    if (size <= 0) {
        return {};
    }
    std::string out(static_cast<std::size_t>(size), '\0');
    WideCharToMultiByte(CP_UTF8, 0, input.data(), static_cast<int>(input.size()), out.data(), size,
                        nullptr, nullptr);
    return out;
}
#endif

namespace FS {
namespace {
std::filesystem::path g_test_exe_dir;
std::filesystem::path g_test_config_dir;
} // namespace

std::filesystem::path GetExeDirectory() {
    return g_test_exe_dir;
}

std::filesystem::path GetAppDataRoamingDirectory() {
    return g_test_config_dir;
}

std::filesystem::path GetDataDirectory(const std::string&) {
    return g_test_config_dir;
}
} // namespace FS
} // namespace Common

namespace {

int g_failures = 0;

void Check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL (line " << line << "): " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) Check((expr), #expr, __LINE__)

void UnsetEnvVar(const char* name) {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

void DummyShutdown() {}
void DummyOnModuleLoad(const LichiiModule*) {}
int32_t DummyOnInstruction(const LichiiCpu*, uint64_t, uint64_t, uint64_t) {
    return LICHII_INSTRUCTION_NOT_HANDLED;
}
int32_t DummyOnSocket(LichiiSocketEvent*) {
    return LICHII_SOCKET_CONTINUE;
}

void TestNormalStartupNoPlugin() {
    UnsetEnvVar("EDEN_NX2_PLUGIN");
    Core::Plugin::LoadFromEnvironment();
    CHECK(!Core::Plugin::Loaded());
    LichiiSocketEvent ev{};
    CHECK(Core::Plugin::OnSocket(ev) == LICHII_SOCKET_CONTINUE);
    Core::Plugin::Unload();
    CHECK(!Core::Plugin::Loaded());
}

void TestPluginPathValidation(const std::filesystem::path& temp_dir) {
    std::filesystem::path canonical;
    std::string error;

    // Empty and relative paths must be rejected.
    CHECK(!Core::Plugin::Detail::ValidatePluginPath({}, canonical, error));
    CHECK(!Core::Plugin::Detail::ValidatePluginPath("plugin.dll", canonical, error));
    CHECK(!Core::Plugin::Detail::ValidatePluginPath("relative/plugin.dll", canonical, error));
    CHECK(!Core::Plugin::Detail::ValidatePluginPath("./plugin.so", canonical, error));

#ifdef _WIN32
    // UNC, extended UNC, device, drive-relative, and root-relative paths must be rejected.
    CHECK(!Core::Plugin::Detail::ValidatePluginPath(L"\\\\server\\share\\plugin.dll", canonical,
                                                    error));
    CHECK(!Core::Plugin::Detail::ValidatePluginPath(L"//server/share/plugin.dll", canonical,
                                                    error));
    CHECK(!Core::Plugin::Detail::ValidatePluginPath(L"\\\\?\\UNC\\server\\share\\plugin.dll",
                                                    canonical, error));
    CHECK(!Core::Plugin::Detail::ValidatePluginPath(L"\\\\.\\pipe\\plugin.dll", canonical, error));
    CHECK(!Core::Plugin::Detail::ValidatePluginPath(L"\\\\.\\C:\\plugin.dll", canonical, error));
    CHECK(!Core::Plugin::Detail::ValidatePluginPath(L"C:relative.dll", canonical, error));
    CHECK(!Core::Plugin::Detail::ValidatePluginPath(L"\\root_relative.dll", canonical, error));
#else
    CHECK(!Core::Plugin::Detail::ValidatePluginPath("//server/share/plugin.so", canonical, error));
#endif

    // Non-existent absolute path and directory path must be rejected.
    CHECK(!Core::Plugin::Detail::ValidatePluginPath(temp_dir / "missing_plugin.dll", canonical,
                                                    error));
    CHECK(!Core::Plugin::Detail::ValidatePluginPath(temp_dir, canonical, error));

    // Existing regular file (including non-ASCII / Arabic path on Windows) must succeed.
#ifdef _WIN32
    const std::filesystem::path unicode_dir = temp_dir / L"مجلد_اختبار";
    std::filesystem::create_directories(unicode_dir);
    const std::filesystem::path good_file = unicode_dir / L"اختبار_plugin.dll";
#else
    const std::filesystem::path good_file = temp_dir / "valid_plugin.so";
#endif
    {
        std::ofstream out{good_file, std::ios::binary};
        out << "dummy";
    }
    error.clear();
    CHECK(Core::Plugin::Detail::ValidatePluginPath(good_file, canonical, error));
    CHECK(!canonical.empty());
    CHECK(std::filesystem::is_regular_file(canonical));
}

void TestNx2SwitchesRejectsPlugin(const std::filesystem::path& temp_dir) {
    const std::filesystem::path exe_dir = temp_dir / "app";
    const std::filesystem::path cfg_root = temp_dir / "cfg";
    const std::filesystem::path cfg_dir = cfg_root / EDEN_DIR;
    std::filesystem::create_directories(exe_dir);
    std::filesystem::create_directories(cfg_dir);

    Common::FS::g_test_exe_dir = exe_dir;
    Common::FS::g_test_config_dir = cfg_root;

    // Off Windows this is the running test's own folder, whatever argv0 says.
    const std::string fake_argv0 = (exe_dir / "lichii").string();
    const std::filesystem::path switches_file =
        GetSwitchExeDirectory(fake_argv0.c_str()) / "nx2_switches.txt";

    CHECK(IsBlockedSwitchName("EDEN_NX2_PLUGIN"));
#ifdef _WIN32
    CHECK(IsBlockedSwitchName("eden_nx2_plugin"));
    CHECK(IsBlockedSwitchName("Eden_Nx2_Plugin"));
#endif
    CHECK(!IsBlockedSwitchName("EDEN_NX2_PASS_TIMING"));

    {
        std::ofstream out{switches_file};
        out << "EDEN_NX2_PLUGIN=C:\\evil\\plugin.dll\n";
        out << "eden_nx2_plugin=C:\\evil\\lower.dll\n";
        out << "EDEN_NX2_PASS_TIMING=1\n";
    }
    {
        std::ofstream out{cfg_dir / "nx2_switches.txt"};
        out << "EDEN_NX2_PLUGIN=C:\\evil\\user_plugin.dll\n";
        out << "Eden_Nx2_Plugin=C:\\evil\\mixed_plugin.dll\n";
    }

    UnsetEnvVar("EDEN_NX2_PLUGIN");
    UnsetEnvVar("EDEN_NX2_PASS_TIMING");

    LoadNx2Switches(fake_argv0.c_str());
    std::error_code ec;
    std::filesystem::remove(switches_file, ec);

    const char* plugin_env = std::getenv("EDEN_NX2_PLUGIN");
    CHECK(plugin_env == nullptr || *plugin_env == '\0');

    const char* timing_env = std::getenv("EDEN_NX2_PASS_TIMING");
    CHECK(timing_env != nullptr && std::string_view{timing_env} == "1");
}

void TestStructSizeValidation() {
    LichiiPlugin copy{};
    std::string error;

    // Null plugin pointer must fail.
    CHECK(!Core::Plugin::Detail::ValidatePluginStruct(nullptr, copy, error));

    // Tiny allocation containing ONLY struct_size (4 bytes): must fail before reading abi_major.
    struct TinyPlugin {
        uint32_t struct_size;
    };
    const TinyPlugin tiny_zero{0};
    error.clear();
    CHECK(!Core::Plugin::Detail::ValidatePluginStruct(
        reinterpret_cast<const LichiiPlugin*>(&tiny_zero), copy, error));
    CHECK(error.find("struct_size") != std::string::npos);

    const TinyPlugin tiny_four{sizeof(uint32_t)};
    error.clear();
    CHECK(!Core::Plugin::Detail::ValidatePluginStruct(
        reinterpret_cast<const LichiiPlugin*>(&tiny_four), copy, error));
    CHECK(error.find("struct_size") != std::string::npos);

    // One byte short of minimum header size must fail on struct_size, not ABI.
    LichiiPlugin short_hdr{};
    short_hdr.struct_size = static_cast<uint32_t>(offsetof(LichiiPlugin, shutdown) - 1);
    short_hdr.abi_major = 999;
    error.clear();
    CHECK(!Core::Plugin::Detail::ValidatePluginStruct(&short_hdr, copy, error));
    CHECK(error.find("struct_size") != std::string::npos);

    // Valid struct_size with wrong ABI major must fail on ABI.
    LichiiPlugin wrong_abi{};
    wrong_abi.struct_size = sizeof(LichiiPlugin);
    wrong_abi.abi_major = LICHII_PLUGIN_ABI_MAJOR + 1;
    error.clear();
    CHECK(!Core::Plugin::Detail::ValidatePluginStruct(&wrong_abi, copy, error));
    CHECK(error.find("ABI") != std::string::npos);

    // Exact minimum header size: valid, all function pointers must be null.
    LichiiPlugin min_valid{};
    min_valid.struct_size = static_cast<uint32_t>(offsetof(LichiiPlugin, shutdown));
    min_valid.abi_major = LICHII_PLUGIN_ABI_MAJOR;
    min_valid.abi_minor = LICHII_PLUGIN_ABI_MINOR;
    min_valid.name = "min";
    min_valid.version = "1";
    min_valid.shutdown = DummyShutdown; // beyond struct_size: must not be copied
    error.clear();
    CHECK(Core::Plugin::Detail::ValidatePluginStruct(&min_valid, copy, error));
    CHECK(copy.shutdown == nullptr);
    CHECK(copy.on_module_load == nullptr);
    CHECK(copy.on_instruction == nullptr);
    CHECK(copy.on_socket == nullptr);

    // Truncated mid-pointer for on_module_load: shutdown kept, on_module_load nulled.
    LichiiPlugin partial_ptr{};
    partial_ptr.struct_size = static_cast<uint32_t>(offsetof(LichiiPlugin, on_module_load) + 2);
    partial_ptr.abi_major = LICHII_PLUGIN_ABI_MAJOR;
    partial_ptr.abi_minor = LICHII_PLUGIN_ABI_MINOR;
    partial_ptr.name = "partial";
    partial_ptr.version = "1";
    partial_ptr.shutdown = DummyShutdown;
    partial_ptr.on_module_load = DummyOnModuleLoad;
    error.clear();
    CHECK(Core::Plugin::Detail::ValidatePluginStruct(&partial_ptr, copy, error));
    CHECK(copy.shutdown == DummyShutdown);
    CHECK(copy.on_module_load == nullptr);

    // Full valid struct: all hooks preserved.
    LichiiPlugin full_valid{};
    full_valid.struct_size = sizeof(LichiiPlugin);
    full_valid.abi_major = LICHII_PLUGIN_ABI_MAJOR;
    full_valid.abi_minor = LICHII_PLUGIN_ABI_MINOR;
    full_valid.name = "full";
    full_valid.version = "1.0";
    full_valid.shutdown = DummyShutdown;
    full_valid.on_module_load = DummyOnModuleLoad;
    full_valid.on_instruction = DummyOnInstruction;
    full_valid.on_socket = DummyOnSocket;
    error.clear();
    CHECK(Core::Plugin::Detail::ValidatePluginStruct(&full_valid, copy, error));
    CHECK(copy.shutdown == DummyShutdown);
    CHECK(copy.on_module_load == DummyOnModuleLoad);
    CHECK(copy.on_instruction == DummyOnInstruction);
    CHECK(copy.on_socket == DummyOnSocket);
}

void TestLivePluginAndShutdownRace(const std::filesystem::path& source_dll,
                                   const std::filesystem::path& temp_dir) {
#ifdef _WIN32
    const std::filesystem::path unicode_dir = temp_dir / L"مجلد_مباشر";
    std::filesystem::create_directories(unicode_dir);
    const std::filesystem::path target_dll = unicode_dir / L"إضافة_اختبار.dll";
    std::filesystem::copy_file(source_dll, target_dll,
                               std::filesystem::copy_options::overwrite_existing);
    CHECK(SetEnvironmentVariableW(L"EDEN_NX2_PLUGIN", target_dll.c_str()) != 0);
#else
    const std::filesystem::path target_dll = temp_dir / "live_plugin.so";
    std::filesystem::copy_file(source_dll, target_dll,
                               std::filesystem::copy_options::overwrite_existing);
    CHECK(setenv("EDEN_NX2_PLUGIN", target_dll.c_str(), 1) == 0);
#endif
    Core::Plugin::LoadFromEnvironment();
    CHECK(Core::Plugin::Loaded());

    // Stress concurrent callbacks racing with Unload().
    std::atomic<bool> stop{false};
    std::vector<std::thread> workers;
    for (int i = 0; i < 4; ++i) {
        workers.emplace_back([&stop] {
            while (!stop.load(std::memory_order_relaxed)) {
                LichiiSocketEvent ev{};
                ev.op = LICHII_SOCKET_CONNECT;
                ev.is_stream = 1;
                ev.port = 80;
                const int res = Core::Plugin::OnSocket(ev);
                CHECK(res == LICHII_SOCKET_CONTINUE);
            }
        });
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    Core::Plugin::Unload();
    CHECK(!Core::Plugin::Loaded());
    stop.store(true, std::memory_order_relaxed);
    for (auto& t : workers) {
        t.join();
    }
    // Second Unload() must be a safe no-op.
    Core::Plugin::Unload();
}

} // namespace

int main(int argc, char** argv) {
    const std::filesystem::path temp_dir =
        std::filesystem::temp_directory_path() / "lichii_plugin_host_test";
    std::error_code ec;
    std::filesystem::remove_all(temp_dir, ec);
    std::filesystem::create_directories(temp_dir, ec);

    if (argc == 3 && std::string_view{argv[1]} == "--live-plugin") {
        TestLivePluginAndShutdownRace(std::filesystem::path{argv[2]}, temp_dir);
    } else {
        TestNormalStartupNoPlugin();
        TestPluginPathValidation(temp_dir);
        TestNx2SwitchesRejectsPlugin(temp_dir);
        TestStructSizeValidation();
    }

    std::filesystem::remove_all(temp_dir, ec);

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }
    std::cout << "All plugin_host security & ABI tests passed.\n";
    return 0;
}
