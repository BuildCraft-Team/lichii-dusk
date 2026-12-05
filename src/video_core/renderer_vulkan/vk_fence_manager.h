// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <type_traits>

#include "video_core/fence_manager.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_query_cache.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"

namespace Core {
class System;
}

namespace VideoCore {
class RasterizerInterface;
}

namespace Vulkan {

class Device;
class Scheduler;

class InnerFence : public VideoCommon::FenceBase {
public:
    InnerFence() noexcept : FenceBase{true} {}
    explicit InnerFence(Scheduler& scheduler_, bool is_stubbed_) noexcept;
    ~InnerFence() = default;

    InnerFence(const InnerFence&) noexcept = default;
    InnerFence& operator=(const InnerFence&) noexcept = default;
    InnerFence(InnerFence&&) noexcept = default;
    InnerFence& operator=(InnerFence&&) noexcept = default;

    /// submit_now: never deferred (Scheduler::DeferFlush).
    void Queue(bool submit_now = false);

    bool IsSignaled() const;

    void Wait();

private:
    Scheduler* scheduler{};
    u64 wait_tick = 0;
};
static_assert(std::is_trivially_destructible_v<InnerFence>);
using Fence = InnerFence;

struct FenceManagerParams {
    using FenceType = Fence;
    using BufferCacheType = BufferCache;
    using TextureCacheType = TextureCache;
    using QueryCacheType = QueryCache;

    static constexpr bool HAS_ASYNC_CHECK = true;
};

using GenericFenceManager = VideoCommon::FenceManager<FenceManagerParams>;

class FenceManager final : public GenericFenceManager {
public:
    explicit FenceManager(VideoCore::RasterizerInterface& rasterizer, Tegra::GPU& gpu,
                          TextureCache& texture_cache, BufferCache& buffer_cache,
                          QueryCache& query_cache, const Device& device, Scheduler& scheduler);
    ~FenceManager() override;

protected:
    Fence CreateFence(bool is_stubbed) override;
    void QueueFence(Fence& fence) override;
    bool IsFenceSignaled(Fence& fence) const override;
    void WaitFence(Fence& fence) override;
    void SubmitDeferredWork() override;

private:
    Scheduler& scheduler;
};

} // namespace Vulkan
