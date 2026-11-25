// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstring>
#include <memory>
#include <vector>

#include "common/common_types.h"

namespace VideoCommon {

/// The registers RasterizerVulkan::UpdateVertexInput builds a dynamic vertex input state from:
/// every attribute's format word, every binding's stride, divisor and instancing, the bindings the
/// buffer cache repacks, and how many of each the device takes. The build reads nothing else, so
/// equal keys build equal states. From jpkto/Lichii e7581fa9f6.
struct VertexInputKey {
    static constexpr size_t MaxEntries = 32;

    std::array<u32, MaxEntries> attributes{};
    std::array<u32, MaxEntries> strides{};
    std::array<u32, MaxEntries> divisors{};
    u32 instanced{};
    u32 repacked{};
    u32 num_attributes{};
    u32 num_bindings{};

    [[nodiscard]] bool operator==(const VertexInputKey&) const = default;

    [[nodiscard]] u64 Hash() const noexcept {
        constexpr u64 K0 = 0x9E3779B97F4A7C15ULL;
        constexpr u64 K1 = 0xBF58476D1CE4E5B9ULL;
        constexpr u64 K2 = 0x94D049BB133111EBULL;
        constexpr u64 K3 = 0xFF51AFD7ED558CCDULL;
        const auto load64 = [](const u32* ptr) noexcept -> u64 {
            u64 v;
            std::memcpy(&v, ptr, sizeof(v));
            return v;
        };
        u64 h0 = K0 ^ ((u64{num_attributes} << 32) | num_bindings);
        u64 h1 = K1 ^ (u64{instanced} | (u64{repacked} << 32));
        u64 h2 = K2;
        u64 h3 = K3;
        static_assert(MaxEntries % 8 == 0);
        for (size_t i = 0; i < MaxEntries; i += 8) {
            h0 = (h0 ^ load64(&attributes[i + 0])) * K3;
            h1 = (h1 ^ load64(&attributes[i + 2])) * K1;
            h2 = (h2 ^ load64(&attributes[i + 4])) * K2;
            h3 = (h3 ^ load64(&attributes[i + 6])) * K0;
        }
        for (size_t i = 0; i < MaxEntries; i += 8) {
            h0 = (h0 ^ load64(&strides[i + 0])) * K1;
            h1 = (h1 ^ load64(&strides[i + 2])) * K2;
            h2 = (h2 ^ load64(&strides[i + 4])) * K3;
            h3 = (h3 ^ load64(&strides[i + 6])) * K0;
        }
        for (size_t i = 0; i < MaxEntries; i += 8) {
            h0 = (h0 ^ load64(&divisors[i + 0])) * K2;
            h1 = (h1 ^ load64(&divisors[i + 2])) * K3;
            h2 = (h2 ^ load64(&divisors[i + 4])) * K0;
            h3 = (h3 ^ load64(&divisors[i + 6])) * K1;
        }
        u64 hash = (h0 * K0) ^ (std::rotl(h1, 17) * K1) ^ (std::rotl(h2, 31) * K2) ^
                   (std::rotl(h3, 47) * K3);
        hash ^= hash >> 30;
        hash *= K1;
        hash ^= hash >> 27;
        hash *= K2;
        hash ^= hash >> 31;
        return hash;
    }
};

/// Built vertex input states by their keys, direct-mapped. A state is immutable once built and
/// shared with the recorded commands that set it, so replacing an entry never frees a state a
/// pending command still reads.
template <typename State>
class VertexInputCache {
public:
    static constexpr size_t NumEntries = 256;

    [[nodiscard]] std::shared_ptr<const State> Find(const VertexInputKey& key, u64 hash) const {
        if (entries.empty()) {
            return nullptr;
        }
        const Entry& entry = entries[hash % NumEntries];
        if (entry.state == nullptr || entry.hash != hash || !(entry.key == key)) {
            return nullptr;
        }
        return entry.state;
    }

    void Insert(const VertexInputKey& key, u64 hash, std::shared_ptr<const State> state) {
        if (entries.empty()) {
            entries.resize(NumEntries);
        }
        Entry& entry = entries[hash % NumEntries];
        entry.hash = hash;
        entry.key = key;
        entry.state = std::move(state);
    }

private:
    struct Entry {
        u64 hash{};
        VertexInputKey key{};
        std::shared_ptr<const State> state;
    };
    std::vector<Entry> entries;
};

} // namespace VideoCommon
