// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// FRINTA on scalar singles and doubles: ties away from zero, whatever the rounding mode of the
// FPCR, and never Inexact.

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/common_types.h"

#ifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wshadow"
#endif
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/exclusive_monitor.h"
#ifdef __GNUC__
#pragma GCC diagnostic pop
#endif

namespace {

using namespace Dynarmic;

constexpr u64 CodeStart = 0x1000;
constexpr u32 FrintaSingle = 0x1E264000; // frinta s0, s0
constexpr u32 FrintaDouble = 0x1E664000; // frinta d0, d0
constexpr u32 Svc0 = 0xD4000001;
constexpr u32 Lanes = 16;

/// Rounds v0 to v15 into v16 to v31
class RoundEnv final : public A64::UserCallbacks {
public:
    explicit RoundEnv(u32 opcode_) : opcode{opcode_} {}

    std::optional<std::uint32_t> MemoryReadCode(u64 vaddr) override {
        const u32 index = static_cast<u32>((vaddr - CodeStart) / 4);
        return index < Lanes ? opcode | (index << 5) | (index + Lanes) : Svc0;
    }
    u64 MemoryRead(u64, size_t) override { return 0; }
    A64::Vector MemoryRead128(u64) override { return {}; }
    void MemoryWrite(u64, u64, size_t) override {}
    void MemoryWrite128(u64, A64::Vector) override {}
    void CallSVC(std::uint32_t) override { jit->HaltExecution(); }
    void ExceptionRaised(u64, A64::Exception) override {}
    void AddTicks(u64) override {}
    u64 GetTicksRemaining() override { return 0; }
    u64 GetCNTPCT() override { return 0; }

    A64::Jit* jit = nullptr;

private:
    u32 opcode;
};

template <typename Float, typename Bits>
void TestRounding(u32 opcode, std::vector<Bits> inputs, Bits exponent, Bits quiet, Bits default_nan) {
    std::mt19937_64 random{1};
    for (size_t i = 0; i < 20'000; ++i) {
        inputs.push_back(static_cast<Bits>(random()));
        // Around the ties, where a random bit pattern almost never lands
        const Float half = static_cast<Float>(static_cast<s64>(random() % 20'001) - 10'000) / 2;
        inputs.push_back(std::bit_cast<Bits>(half));
        inputs.push_back(std::bit_cast<Bits>(std::nextafter(half, Float{0})));
    }
    inputs.resize((inputs.size() + Lanes - 1) / Lanes * Lanes);

    RoundEnv env{opcode};
    ExclusiveMonitor monitor{1};
    A64::UserConfig config{};
    config.callbacks = &env;
    config.global_monitor = &monitor;
    config.enable_cycle_counting = false;
    A64::Jit jit{config};
    env.jit = &jit;

    constexpr Bits sign = Bits{1} << (sizeof(Bits) * 8 - 1);
    // Rounding mode, flush to zero and default NaN
    for (u32 mode = 0; mode < 16; ++mode) {
        const bool uses_default_nan = (mode & 8) != 0;
        size_t wrong = 0;
        for (size_t first = 0; first < inputs.size(); first += Lanes) {
            std::array<A64::Vector, 32> vectors{};
            u32 expected_flags = 0;
            for (u32 lane = 0; lane < Lanes; ++lane) {
                const Bits input = inputs[first + lane];
                vectors[lane] = {input, 0};
                if ((input & ~sign) > exponent && (input & quiet) == 0) {
                    expected_flags = 1; // Invalid Operation, for a signalling NaN only
                }
            }
            jit.SetVectors(vectors);
            jit.SetPC(CodeStart);
            jit.SetFpcr(mode << 22);
            jit.SetFpsr(0);
            jit.Run();
            wrong += jit.GetFpsr() != expected_flags;
            const auto results = jit.GetVectors();
            for (u32 lane = 0; lane < Lanes; ++lane) {
                const Bits input = inputs[first + lane];
                const bool is_nan = (input & ~sign) > exponent;
                const Bits expected =
                    !is_nan            ? std::bit_cast<Bits>(std::round(std::bit_cast<Float>(input)))
                    : uses_default_nan ? default_nan
                                       : static_cast<Bits>(input | quiet);
                wrong += results[Lanes + lane] != A64::Vector{expected, 0};
            }
        }
        INFO("FPCR mode bits " << mode);
        CHECK(wrong == 0);
    }
}

} // Anonymous namespace

TEST_CASE("JIT: FRINTA on singles rounds ties away from zero", "[jit]") {
    std::vector<u32> inputs{
        0x00000000, 0x3EFFFFFF, 0x3F000000, 0x3F000001, 0x3F7FFFFF, 0x3F800000, 0x3FC00000,
        0x40200000, 0x4AFFFFFF, 0x4B000000, 0x4B000001, 0x4B7FFFFF, 0x7F7FFFFF, 0x7F800000,
        0x7F800001, 0x7FBFFFFF, 0x7FC00000, 0x7FC12345, 0x7FFFFFFF, 0x00000001, 0x007FFFFF,
        0x00800000};
    for (size_t i = 0, count = inputs.size(); i < count; ++i) {
        inputs.push_back(inputs[i] | 0x80000000);
    }
    TestRounding<float, u32>(FrintaSingle, inputs, 0x7F800000, 0x00400000, 0x7FC00000);
}

TEST_CASE("JIT: FRINTA on doubles rounds ties away from zero", "[jit]") {
    std::vector<u64> inputs{
        0x0000000000000000, 0x3FDFFFFFFFFFFFFF, 0x3FE0000000000000, 0x3FE0000000000001,
        0x3FEFFFFFFFFFFFFF, 0x3FF0000000000000, 0x3FF8000000000000, 0x4004000000000000,
        0x432FFFFFFFFFFFFF, 0x4330000000000000, 0x4330000000000001, 0x43300000FFFFFFFF,
        0x4330000100000000, 0x7FEFFFFFFFFFFFFF, 0x7FF0000000000000, 0x7FF0000000000001,
        0x7FF7FFFFFFFFFFFF, 0x7FF8000000000000, 0x7FF8123456789ABC, 0x7FFFFFFFFFFFFFFF,
        0x0000000000000001, 0x000FFFFFFFFFFFFF, 0x0010000000000000};
    for (size_t i = 0, count = inputs.size(); i < count; ++i) {
        inputs.push_back(inputs[i] | 0x8000000000000000);
    }
    TestRounding<double, u64>(FrintaDouble, inputs, 0x7FF0000000000000, 0x0008000000000000,
                              0x7FF8000000000000);
}
