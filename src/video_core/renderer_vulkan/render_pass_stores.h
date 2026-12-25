// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/common_types.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

/// What shaders and transform feedback write to besides the attachments: of a pipeline, or of all
/// draws of a render pass.
struct ShaderStores {
    /// Where the writes come from: only the fragment shader, or any graphics stage.
    VkPipelineStageFlags stages{};
    /// Some may go to a buffer, which can be read as anything a buffer can be bound as.
    bool buffers{};

    static constexpr ShaderStores Any() noexcept {
        return {VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, true};
    }

    explicit constexpr operator bool() const noexcept {
        return stages != 0;
    }

    constexpr ShaderStores& operator|=(const ShaderStores& other) noexcept {
        stages |= other.stages;
        buffers |= other.buffers;
        return *this;
    }
};

struct PassEndBarrier {
    VkPipelineStageFlags src_stages{};
    VkAccessFlags src_access{};
    VkPipelineStageFlags dst_stages{};
    VkAccessFlags dst_access{};
};

/**
 * The global barrier after a render pass: what it wrote, against everything recorded after it.
 * Attachments and storage images are only read by shaders, as attachments or by transfers.
 *
 * @param aspect_mask The attachments' aspects: 1 for color, 2 for depth or stencil.
 * @param stores      What the pass's draws wrote besides them.
 */
[[nodiscard]] constexpr PassEndBarrier MakePassEndBarrier(u8 aspect_mask,
                                                          const ShaderStores& stores) noexcept {
    PassEndBarrier barrier{
        .src_stages = 0,
        .src_access = 0,
        .dst_stages = vk::PIPELINE_STAGE_GRAPHICS_COMPUTE,
        .dst_access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                      VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                      VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                      VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
    };
    if ((aspect_mask & 1u) != 0) {
        barrier.src_stages |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        barrier.src_access |= VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    }
    if ((aspect_mask & 2u) != 0) {
        barrier.src_stages |=
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        barrier.src_access |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    }
    if (stores) {
        barrier.src_stages |= stores.stages;
        barrier.src_access |= VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dst_stages = vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER;
        barrier.dst_access |= VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        if (stores.buffers) {
            barrier.dst_access |= VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT |
                                  VK_ACCESS_INDEX_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
        }
    }
    return barrier;
}

} // namespace Vulkan
