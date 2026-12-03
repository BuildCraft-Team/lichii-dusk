// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <mutex>

#include "common/common_types.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

/// The Duskbloods' motion vectors and depth from its DLSS / FSR 3.1 evaluations, ring-buffered for
/// optical flow frame generation, which runs at present after the game reused its targets.
/// TextureCacheRuntime writes into the next slot while optical flow frame generation runs and is
/// not paused (EDEN_NX2_FG_GAME_MV=0 turns it off, leaving the luma block search); FrameGen pops
/// slots in FIFO order so FRAMES_AHEAD=2 pipelining cannot overwrite frame N with frame N+1.
struct FrameGenGameInputs {
    static constexpr size_t RING_SIZE = 4;

    struct Capture {
        VkImageView motion{}; ///< R16G16_SFLOAT; the region [0, render_size) holds the vectors
        VkImageView depth{};  ///< The depth aspect
        VkExtent2D render_size{};
        /// Turns a motion vector into a UV offset to the previous frame (the DLSS contract).
        std::array<f32, 2> motion_scale{};
        u64 sequence{};            ///< Counts the captures; 0 before the first
        bool depth_inverted{true}; ///< True when larger depth is nearer (reversed Z)
        bool reset{};              ///< The upscaler started its history again here (a cut, a load)
    };

    struct Slot {
        vk::Image motion_image;
        vk::ImageView motion_view;
        vk::Image depth_image;
        vk::ImageView depth_view;
        Capture capture;
        bool initialized{};
    };

    /// Returns the next unread capture in FIFO order, or the last consumed capture when no new
    /// capture arrived since the previous present (empty Capture before the first capture).
    [[nodiscard]] Capture PopForPresent() const {
        std::scoped_lock lock{mutex};
        if (write_cursor == 0) {
            return {};
        }
        // Cap buffered lag to 2 frames (FRAMES_AHEAD=2) so skipped presents cannot accumulate
        // multi-frame phase drift; skipping ahead flags reset so history re-primes cleanly.
        bool skipped = false;
        if (write_cursor > read_cursor + 2) {
            read_cursor = write_cursor - 2;
            skipped = true;
        }
        if (read_cursor < write_cursor) {
            Capture out = slots[read_cursor % RING_SIZE].capture;
            ++read_cursor;
            if (skipped) {
                out.reset = true;
            }
            last_popped = out;
            return out;
        }
        return last_popped;
    }

    /// Drops any unread captures while paused so resuming never reads pre-pause frames.
    void ClearPending() const {
        std::scoped_lock lock{mutex};
        read_cursor = write_cursor;
        last_popped = {};
    }

    mutable std::mutex mutex;
    /// Set by FrameGen while frame generation is paused: TextureCacheRuntime copies nothing then.
    mutable std::atomic_bool paused{};
    std::array<Slot, RING_SIZE> slots;
    u64 write_cursor{};
    mutable u64 read_cursor{};
    mutable Capture last_popped;
    VkFormat depth_format{VK_FORMAT_UNDEFINED};
    VkExtent2D capacity{};
};

/// Where the game's image lies in a presented frame: the region, in the frame's pixels, and the
/// part of the game's image shown there (left, top, right, bottom in its UV; swapped when flipped).
struct FrameGenScreen {
    VkRect2D rect{};
    std::array<f32, 4> crop{0.0f, 0.0f, 1.0f, 1.0f};
};

} // namespace Vulkan
