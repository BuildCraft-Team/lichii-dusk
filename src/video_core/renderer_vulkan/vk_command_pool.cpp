// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <cstddef>

#include "video_core/renderer_vulkan/vk_command_pool.h"
#include "video_core/renderer_vulkan/vk_master_semaphore.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

constexpr size_t COMMAND_BUFFER_POOL_SIZE = 32;

struct CommandPool::Pool {
    vk::CommandPool handle;
    vk::CommandBuffers cmdbufs;
    u64 last_used_tick{};
};

CommandPool::CommandPool(MasterSemaphore& master_semaphore_, const Device& device_)
    : master_semaphore{master_semaphore_}, device{device_} {
    reset_command_pool = reinterpret_cast<PFN_vkResetCommandPool>(
        device.GetDispatchLoader().vkGetDeviceProcAddr(*device.GetLogical(), "vkResetCommandPool"));
    AllocatePool();
}

CommandPool::~CommandPool() = default;

void CommandPool::AllocatePool() {
    Pool& pool = pools.emplace_back();
    const VkCommandPoolCreateFlags flags =
        reset_command_pool != nullptr
            ? VK_COMMAND_POOL_CREATE_TRANSIENT_BIT
            : (VK_COMMAND_POOL_CREATE_TRANSIENT_BIT |
               VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT);
    pool.handle = device.GetLogical().CreateCommandPool({
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .pNext = nullptr,
        .flags = flags,
        .queueFamilyIndex = device.GetGraphicsFamily(),
    });
    pool.cmdbufs = pool.handle.Allocate(COMMAND_BUFFER_POOL_SIZE);
    pool.last_used_tick = 0;
}

VkCommandBuffer CommandPool::Commit() {
    if (next_cmdbuf_index == COMMAND_BUFFER_POOL_SIZE) {
        auto find_free_pool = [this]() -> size_t {
            for (size_t i = 0; i < pools.size(); ++i) {
                if (i != current_pool_index && master_semaphore.IsFree(pools[i].last_used_tick)) {
                    return i;
                }
            }
            return pools.size();
        };
        size_t free_index = find_free_pool();
        if (free_index == pools.size()) {
            master_semaphore.Refresh();
            free_index = find_free_pool();
        }
        if (free_index < pools.size()) {
            if (reset_command_pool != nullptr) {
                vk::Check(reset_command_pool(*device.GetLogical(), *pools[free_index].handle, 0));
            }
            current_pool_index = free_index;
        } else {
            AllocatePool();
            current_pool_index = pools.size() - 1;
        }
        next_cmdbuf_index = 0;
    }
    Pool& pool = pools[current_pool_index];
    pool.last_used_tick = (std::max)(pool.last_used_tick, master_semaphore.CurrentTick());
    return pool.cmdbufs[next_cmdbuf_index++];
}

} // namespace Vulkan
