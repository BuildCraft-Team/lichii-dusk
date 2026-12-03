// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <mutex>

#include "common/common_types.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

/// The Duskbloods' motion vectors and depth from its last DLSS / FSR 3.1 evaluation, copied for
/// optical flow frame generation, which runs at present, after the game reused its targets.
/// TextureCacheRuntime writes it while optical flow frame generation runs and is not paused
/// (EDEN_NX2_FG_GAME_MV=0 turns it off, leaving the luma block search); FrameGen reads the
/// latest capture.
struct FrameGenGameInputs {
    struct Capture {
        VkImageView motion{}; ///< R16G16_SFLOAT; the region [0, render_size) holds the vectors
        VkImageView depth{};  ///< The depth aspect, reversed (larger is nearer)
        VkExtent2D render_size{};
        /// Turns a motion vector into a UV offset to the previous frame (the DLSS contract).
        std::array<f32, 2> motion_scale{};
        u64 sequence{}; ///< Counts the captures; 0 before the first
        bool reset{};   ///< The upscaler started its history again here (a cut, a load)
    };

    [[nodiscard]] Capture Latest() const {
        std::scoped_lock lock{mutex};
        return latest;
    }

    mutable std::mutex mutex;
    /// Set by FrameGen while frame generation is paused: TextureCacheRuntime copies nothing then.
    mutable std::atomic_bool paused{};
    Capture latest;
    vk::Image motion_image;
    vk::ImageView motion_view;
    vk::Image depth_image;
    vk::ImageView depth_view;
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
