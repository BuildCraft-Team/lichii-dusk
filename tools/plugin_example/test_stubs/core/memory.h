// SPDX-FileCopyrightText: Copyright 2026 Lichii-Dusk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstdint>
#include "common/common_types.h"

namespace Core::Memory {
class Memory {
public:
    bool IsValidVirtualAddressRange(u64, u64) const {
        return false;
    }
    bool ReadBlock(u64, void*, u64) const {
        return false;
    }
    bool WriteBlock(u64, const void*, u64) {
        return false;
    }
    u32 Read32(u64) const {
        return 0;
    }
};
} // namespace Core::Memory
