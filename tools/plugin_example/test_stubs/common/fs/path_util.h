// SPDX-FileCopyrightText: Copyright 2026 Lichii-Dusk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <filesystem>
#include <string>

namespace Common::FS {
std::filesystem::path GetExeDirectory();
std::filesystem::path GetAppDataRoamingDirectory();
std::filesystem::path GetDataDirectory(const std::string& env_var);
} // namespace Common::FS
