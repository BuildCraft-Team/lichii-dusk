// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <cstddef>
#include <vector>

#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;
class MasterSemaphore;

class CommandPool final {
public:
    explicit CommandPool(MasterSemaphore& master_semaphore_, const Device& device_);
    ~CommandPool();

    VkCommandBuffer Commit();

private:
    struct Pool;

    void AllocatePool();

    MasterSemaphore& master_semaphore;
    const Device& device;
    PFN_vkResetCommandPool reset_command_pool{};
    std::vector<Pool> pools;
    size_t current_pool_index{};
    size_t next_cmdbuf_index{};
};

} // namespace Vulkan
