// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <memory>
#include <span>

#include "video_core/query_cache/query_cache_base.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
namespace VideoCore {
class RasterizerInterface;
}

namespace VideoCommon {
class StreamerInterface;
struct SyncValuesStruct;
}

namespace Vulkan {
class Device;
class Scheduler;
class StagingBufferPool;

struct QueryCacheRuntimeImpl;

/// EDEN_NX2_RENDER_QUERY_SYNC_E: a buffer the back obtained at a posted fence or wait for idle
/// for the value syncs GPURender runs there: guest bytes [begin, begin + bytes) at offset.
struct QuerySyncTarget {
    DAddr begin;
    u64 bytes;
    VkBuffer buffer;
    u64 offset;
};
/// GPURender, while it plays such an op: its targets (null otherwise).
inline thread_local const std::vector<QuerySyncTarget>* t_query_sync_targets{};

class QueryCacheRuntime {
public:
    explicit QueryCacheRuntime(VideoCore::RasterizerInterface* rasterizer,
                               Tegra::MaxwellDeviceMemoryManager& device_memory_,
                               Vulkan::BufferCache& buffer_cache_, const Device& device_,
                               const MemoryAllocator& memory_allocator_, Scheduler& scheduler_,
                               StagingBufferPool& staging_pool_,
                               ComputePassDescriptorQueue& compute_pass_descriptor_queue,
                               DescriptorPool& descriptor_pool, TextureCache& texture_cache_);
    ~QueryCacheRuntime();

    template <typename SyncValuesType>
    void SyncValues(std::span<SyncValuesType> values, VkBuffer base_src_buffer = VkBuffer{},
                    bool force_host_sync = false);

    [[nodiscard]] bool HasRegisteredGuestSync(
        std::span<const VideoCommon::SyncValuesStruct> values) const;

    [[nodiscard]] bool HasRegisteredSamplesSync(std::span<const DAddr> addresses) const;

    /// Checks Payload and ZPassPixelCount64 pending syncs under a single buffer_cache.mutex lock.
    /// Returns bitmask of pruned QueryType bits (Payload and/or ZPassPixelCount64).
    [[nodiscard]] u64 TryPruneUnregisteredSyncs(
        bool check_guest, std::span<const VideoCommon::SyncValuesStruct> guest_values,
        bool check_samples);

    void MarkHcrUsed() noexcept;

    [[nodiscard]] bool IsHcrUsed() const noexcept;

    void SyncSingleHostQueryForHcr(VideoCommon::QueryBase* query);

    void SyncHostQueriesOnBufferCreated(std::span<VideoCommon::HostQueryBase* const> queries);

    void SetFastStateHooks(bool* hcr_active_hook, bool* zpass_active_hook) noexcept;

    void Barriers(bool is_prebarrier);

    /// Coalesce QueryCacheRuntime::Barriers(false) with RasterizerVulkan::WaitForIdle()'s
    /// WFI_BARRIER when NotifyWFI syncs pending queries.
    void BeginCoalescedWfi(VkPipelineStageFlags wfi_flags) noexcept;
    [[nodiscard]] bool EndCoalescedWfi() noexcept;

    void EndHostConditionalRendering();

    void PauseHostConditionalRendering();

    void ResumeHostConditionalRendering();

    bool HostConditionalRenderingCompareValue(VideoCommon::LookupData object_1, bool qc_dirty);

    bool HostConditionalRenderingCompareValues(VideoCommon::LookupData object_1,
                                               VideoCommon::LookupData object_2, bool qc_dirty,
                                               bool equal_check);

    VideoCommon::StreamerInterface* GetStreamerInterface(VideoCommon::QueryType query_type);

    void Bind3DEngine(Tegra::Engines::Maxwell3D* maxwell3d);

    void ClearDeferredQueryWfi();

    [[nodiscard]] bool TryDeferWfiInRenderPass();

    template <typename Func>
    void View3DRegs(Func&& func);

private:
    void TraceConditionalRendering(const char* path, bool handled, DAddr address, DAddr address_2 = 0);
    void HostConditionalRenderingCompareValueImpl(VideoCommon::LookupData object, bool is_equal);
    void HostConditionalRenderingCompareBCImpl(DAddr address, bool is_equal,
                                               bool compare_to_zero = false);
    friend struct QueryCacheRuntimeImpl;
    std::unique_ptr<QueryCacheRuntimeImpl> impl;
};

struct QueryCacheParams {
    using RuntimeType = typename Vulkan::QueryCacheRuntime;
};

using QueryCache = VideoCommon::QueryCacheBase<QueryCacheParams>;

} // namespace Vulkan
