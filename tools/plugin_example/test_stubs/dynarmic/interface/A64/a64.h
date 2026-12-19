// SPDX-FileCopyrightText: Copyright 2026 Lichii-Dusk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstdint>

namespace Dynarmic::A64 {
using Vector = std::array<std::uint64_t, 2>;
class Jit {
public:
    std::uint64_t GetRegister(std::size_t) const {
        return 0;
    }
    void SetRegister(std::size_t, std::uint64_t) {}
    std::uint64_t GetSP() const {
        return 0;
    }
    void SetSP(std::uint64_t) {}
    std::uint64_t GetPC() const {
        return 0;
    }
    void SetPC(std::uint64_t) {}
    Vector GetVector(std::size_t) const {
        return {};
    }
    void SetVector(std::size_t, Vector) {}
};
} // namespace Dynarmic::A64
