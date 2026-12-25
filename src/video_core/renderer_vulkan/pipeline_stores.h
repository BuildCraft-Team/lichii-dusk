// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <cstddef>
#include <span>

#include "shader_recompiler/shader_info.h"
#include "video_core/renderer_vulkan/render_pass_stores.h"

namespace Vulkan {

/// Whether the shader may write to a buffer. A storage texel buffer (image_buffer_descriptors) is
/// an image to the shader, but the memory it writes is a buffer's.
[[nodiscard]] inline bool WritesBuffers(const Shader::Info& info) {
    const auto written = [](const auto& desc) { return desc.is_written; };
    return info.stores_global_memory || info.has_unrouted_global_write ||
           std::ranges::any_of(info.storage_buffers_descriptors, written) ||
           std::ranges::any_of(info.image_buffer_descriptors, written);
}

/// `stage_infos` is indexed like GraphicsPipeline's, the fragment shader last.
[[nodiscard]] inline ShaderStores StoresOf(std::span<const Shader::Info> stage_infos) {
    ShaderStores stores{};
    for (std::size_t stage = 0; stage < stage_infos.size(); ++stage) {
        const Shader::Info& info = stage_infos[stage];
        const bool buffers = WritesBuffers(info);
        const bool images = std::ranges::any_of(info.image_descriptors,
                                                [](const auto& desc) { return desc.is_written; });
        if (!buffers && !images && !info.uses_atomic_image_u32) {
            continue;
        }
        // The other stages may run as different ones than their index says (mesh and task
        // programs), or on a device without them, whose stage bits are then invalid.
        stores.stages |= stage + 1 == stage_infos.size() ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
                                                         : VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT;
        // An atomic without a written image is one whose target isn't known.
        stores.buffers |= buffers || !images;
    }
    return stores;
}

} // namespace Vulkan
