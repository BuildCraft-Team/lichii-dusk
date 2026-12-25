// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <string_view>
#include <utility>

#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#include "common/fs/fs_paths.h"
#include "common/fs/path_util.h"

// The NX2 switches are read from the environment (EDEN_NX2_*), which a GUI launch has no way to
// set. nx2_switches.txt holds "NAME=VALUE" lines, one per line, '#' comments. A variable already
// in the real environment always wins, so a launcher script can still override one run; between
// files the later one wins, so the copy shipped with the build can be
// overridden by %APPDATA%\lichii\nx2_switches.txt without editing the one that gets replaced.
// Native plugin loading must only come from the real process environment, never from
// nx2_switches.txt (neither adjacent to the app nor in the user config directory).
static bool IsBlockedSwitchName(std::string_view name) {
    constexpr std::string_view blocked = "EDEN_NX2_PLUGIN";
#ifdef _WIN32
    if (name.size() != blocked.size()) {
        return false;
    }
    for (std::size_t i = 0; i < blocked.size(); ++i) {
        if (std::toupper(static_cast<unsigned char>(name[i])) !=
            static_cast<unsigned char>(blocked[i])) {
            return false;
        }
    }
    return true;
#else
    return name == blocked;
#endif
}

static void ParseSwitchFile(const std::filesystem::path& path,
                            std::map<std::string, std::string>& entries) {
    std::ifstream file{path};
    if (!file) {
        return;
    }
    constexpr const char* blank = " \t\r";
    std::string line;
    while (std::getline(file, line)) {
        line.erase(0, line.find_first_not_of(blank));
        line.erase(line.find_last_not_of(blank) + 1);
        if (line.empty() || line[0] == '#') {
            continue;
        }
        const auto eq = line.find('=');
        if (eq == std::string::npos) {
            continue;
        }
        std::string name = line.substr(0, eq);
        std::string value = line.substr(eq + 1);
        name.erase(name.find_last_not_of(blank) + 1);
        value.erase(0, value.find_first_not_of(blank));
        if (value.size() >= 2 && value.front() == '"' && value.back() == '"') {
            value = value.substr(1, value.size() - 2);
        }
        if (!name.empty() && !IsBlockedSwitchName(name)) {
            entries.insert_or_assign(std::move(name), std::move(value));
        }
    }
}

static std::filesystem::path GetSwitchExeDirectory(const char* argv0) {
#ifdef _WIN32
    (void)argv0;
    return Common::FS::GetExeDirectory();
#else
    std::error_code ec;
#ifdef __linux__
    if (auto exe = std::filesystem::read_symlink("/proc/self/exe", ec); !ec) {
        return exe.parent_path();
    }
#elif defined(__APPLE__)
    std::uint32_t size = 0;
    if (_NSGetExecutablePath(nullptr, &size) != 0 && size != 0) {
        std::string path(size, '\0');
        if (_NSGetExecutablePath(path.data(), &size) == 0) {
            if (const auto exe = std::filesystem::canonical(path.c_str(), ec); !ec) {
                return exe.parent_path();
            }
        }
    }
#endif
    const auto exe = std::filesystem::absolute(argv0, ec);
    return ec ? std::filesystem::path{} : exe.parent_path();
#endif
}

// Built into lichii.exe, so an in-place update brings new defaults while the player's
// nx2_switches.txt is kept: either nx2_switches.txt or the real environment overrides any of them
// (NAME=0 turns one off). Diagnostics stay off by default: EDEN_NX2_STUTTER_TRACE=1 (per-frame
// stall causes) and EDEN_NX2_PASS_TIMING=1 (per-pass GPU times) are turned on in nx2_switches.txt.
constexpr std::pair<const char*, const char*> DuskBuiltinSwitches[] = {
    {"EDEN_NX2_SPLIT", "2"},
    {"EDEN_NX2_FENCE_BATCH", "1"},
    // 2: a present waits for the previous frame only. With 1, a present that finds the previous
    // frame still on the GPU thread also waits for this one (a full drain): 0.5% of v4.5 test 5
    // match presents, each followed by a 39 ms frame (median). =1 in nx2_switches.txt restores it.
    {"EDEN_NX2_FRAMES_AHEAD", "2"},
    // HostTiming sleeps (no spin) at time-critical priority: no busy core on any CPU, and its
    // wakes are not starved by the time-critical guest and GPU threads.
    {"EDEN_NX2_HOSTTIMING_PRIO", "1"},
    {"EDEN_NX2_HOSTTIMING_SPIN", "0"},
    {"EDEN_NX2_PASS_TIMING", "0"},
    // Off: the red lines it hid were CPU writes lost to page re-tracking, fixed by #1829
    // (NoteStoredWrite); FRAMES_AHEAD bounds how far the game runs ahead. =1 (with
    // EDEN_NX2_SYNC_SUBMIT_LAG=N) in nx2_switches.txt brings the wait back.
    {"EDEN_NX2_SYNC_SUBMIT", "0"},
    // Not here on purpose: DUSK_FRONT_SPINS, SHORT_BACK_SPIN, FENCE_FLUSH_US, READBACK_EAGER_SUBMIT
    // and FLUSH_DRAWS keep the defaults in the code (16384 spins, off, 500 us, on, 128 draws), as in
    // v4.5. v4.6.1 built in 64, on, 2000 us, off and 384, which delayed command submission and
    // doubled read-trap re-arms in The Duskbloods (DUSK_FRONT_SPINS applies to The Duskbloods;
    // the other four apply to every title).
};

static void LoadNx2Switches(const char* argv0) {
    // Later files overwrite earlier entries; the real environment is checked only at the end.
    std::map<std::string, std::string> entries{std::begin(DuskBuiltinSwitches),
                                               std::end(DuskBuiltinSwitches)};
    if (const auto exe_dir = GetSwitchExeDirectory(argv0); !exe_dir.empty()) {
        auto switches_dir = exe_dir;
#ifdef __APPLE__
        if (exe_dir.filename() == "MacOS" && exe_dir.parent_path().filename() == "Contents" &&
            exe_dir.parent_path().parent_path().extension() == ".app") {
            switches_dir = exe_dir.parent_path() / "Resources";
        }
#endif
        ParseSwitchFile(switches_dir / "nx2_switches.txt", entries);
    }
#ifdef __linux__
    if (const char* appimage = std::getenv("APPIMAGE"); appimage && *appimage) {
        std::error_code ec;
        const std::filesystem::path path{appimage};
        if (path.is_absolute()) {
            const auto resolved = std::filesystem::canonical(path, ec);
            if (!ec) {
                ParseSwitchFile(resolved.parent_path() / "nx2_switches.txt", entries);
            }
        }
    }
#endif
    std::erase_if(entries, [](const auto& entry) {
        const auto& name = entry.first;
        if (IsBlockedSwitchName(name)) {
            return true;
        }
        return !(name.starts_with("EDEN_NX2_") || name == "EDEN_DKB_FRAME_TRACE" ||
                 name == "EDEN_DKB_GPU_SITES" || name == "EDEN_DKB_INDIRECT_READBACK" ||
                 name == "EDEN_NATIVE_DRAW_CAPTURE" || name == "EDEN_NATIVE_DRAW_DIAGNOSTICS" ||
                 name == "EDEN_NATIVE_FRAME_CAPTURE" || name == "EDEN_NATIVE_SHADER_OVERRIDE_DIR" ||
                 name == "EDEN_PUNCH_HOLE" || name == "EDEN_SEC_RESERVE" ||
                 name == "EDEN_STARFOX_WINDOW_TRACE" ||
                 name == "EDEN_VI2_MAX_RESOLUTION_MODE" ||
                 name == "EGLANTINE_EXPERIMENTAL_STATIC_VERTEX_REPACK" ||
                 name == "EGLANTINE_TEST_VERTEX_REPACK");
    });
#ifdef _WIN32
    const auto config_base = Common::FS::GetAppDataRoamingDirectory();
#else
    const auto config_base = Common::FS::GetDataDirectory("XDG_CONFIG_HOME");
#endif
    if (config_base.is_absolute()) {
        ParseSwitchFile(config_base / EDEN_DIR / "nx2_switches.txt", entries);
    }
    for (const auto& [name, value] : entries) {
        if (std::getenv(name.c_str()) != nullptr) {
            continue;
        }
#ifdef _WIN32
        _putenv_s(name.c_str(), value.c_str());
#else
        setenv(name.c_str(), value.c_str(), 1);
#endif
    }
}
