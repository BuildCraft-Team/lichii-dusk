// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-3.0-or-later

#include <chrono>
#include <cstddef>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <thread>
#include <type_traits>
#include "common/container/unordered_map.h"
#include <utility>
#include <vector>
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "common/bit_util.h"
#include "common/common_types.h"
#include "common/logging.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/gpu_split.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/query_cache/frame_trace.h"
#include "video_core/query_cache/query_cache.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_compute_pass.h"
#include "video_core/renderer_vulkan/vk_query_cache.h"
#include "video_core/renderer_vulkan/vk_resource_pool.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

using Tegra::Engines::Maxwell3D;
using VideoCommon::QueryType;

namespace {
// Tilers skip the samples query write sync and the conditional rendering compares (dbb9e0c5fe).
// Apple GPUs are tilers too: on MoltenVK each sync ends the Metal render pass and adds blit and
// compute encoders, which Metal serializes (#1068).
bool IsTilerQueryDriver(VkDriverId driver_id) {
    return driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY ||
           driver_id == VK_DRIVER_ID_ARM_PROPRIETARY || driver_id == VK_DRIVER_ID_MESA_TURNIP ||
           driver_id == VK_DRIVER_ID_MOLTENVK;
}

class SamplesQueryBank : public VideoCommon::BankBase {
public:
    static constexpr size_t BANK_SIZE = 256;
    static constexpr size_t QUERY_SIZE = 8;
    explicit SamplesQueryBank(const Device& device_, Scheduler& scheduler_, size_t index_)
        : BankBase(BANK_SIZE), device{device_}, scheduler{scheduler_}, index{index_} {
        const auto& dev = device.GetLogical();
        query_pool = dev.CreateQueryPool({
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .queryType = VK_QUERY_TYPE_OCCLUSION,
            .queryCount = BANK_SIZE,
            .pipelineStatistics = 0,
        });
        Reset();
    }

    ~SamplesQueryBank() = default;

    void Reset() override {
        ASSERT(References() == 0);
        const size_t reset_count = initialized ? current_slot : BANK_SIZE;
        initialized = true;
        VideoCommon::BankBase::Reset();
        if (reset_count > 0) {
            const u32 count = static_cast<u32>(reset_count);
            if (device.IsHostQueryResetSupported()) {
                // On the Vulkan worker, ahead of the BeginQuery commands recorded after it: a host
                // reset costs the recording thread ~100 us a bank on AMD's driver. The bank is dead
                // (no query uses it and the GPU is done with it), so nothing else touches the pool.
                scheduler.Record([dev = &device.GetLogical(), pool = *query_pool,
                                  count](vk::CommandBuffer) {
                    dev->ResetQueryPool(pool, 0, count);
                });
            } else {
                scheduler.RequestOutsideRenderPassOperationContext();
                scheduler.Record([pool = *query_pool, count](vk::CommandBuffer cmdbuf) {
                    cmdbuf.ResetQueryPool(pool, 0, count);
                });
            }
        }
        next_bank = 0;
    }

    void AddReference(size_t how_many = 1) {
        BankBase::AddReference(how_many);
        last_used_tick = scheduler.CurrentTick();
    }

    [[nodiscard]] bool IsDead() const {
        return BankBase::IsDead() && scheduler.IsFree(last_used_tick);
    }

    void Sync(size_t start, size_t size, u64 written_tick) {
        const auto& dev = device.GetLogical();
        const auto read = [&] {
            return dev.GetQueryResults(*query_pool, static_cast<u32>(start),
                                       static_cast<u32>(size), sizeof(u64) * size,
                                       &host_results[start], sizeof(u64), VK_QUERY_RESULT_64_BIT);
        };
        // Polled instead of VK_QUERY_RESULT_WAIT_BIT: once the host GPU has passed the submission
        // that wrote these queries, their results are written. If they still aren't, that
        // submission was dropped (the kernel reset a hung ring and recovered without a device
        // loss), and RADV's wait would spin for 20 s per query.
        VkResult query_result = read();
        if (query_result == VK_NOT_READY && !scheduler.IsFree(written_tick) &&
            !VideoCommon::GpuSplit::OnBackThread()) {
            if (!scheduler.IsSubmitted(written_tick) && VideoCommon::GpuSplit::Get().Active()) {
                scheduler.WaitSubmitted(written_tick);
            }
            scheduler.GetMasterSemaphore().Wait(written_tick);
            query_result = read();
        }
        std::optional<std::chrono::steady_clock::time_point> passed_at;
        while (query_result == VK_NOT_READY) {
            if (!scheduler.IsFree(written_tick)) {
                scheduler.GetMasterSemaphore().Refresh();
            }
            if (!passed_at && scheduler.IsFree(written_tick)) {
                passed_at = std::chrono::steady_clock::now();
            }
            if (passed_at &&
                std::chrono::steady_clock::now() - *passed_at > std::chrono::seconds{1}) {
                LOG_CRITICAL(Render_Vulkan,
                             "Occlusion queries {}..{} of bank {} are unavailable 1 s after the "
                             "GPU passed tick {}: their submission was dropped",
                             start, start + size, index, written_tick);
                query_result = VK_ERROR_DEVICE_LOST;
                break;
            }
            std::this_thread::yield();
            query_result = read();
        }
        switch (query_result) {
        case VK_SUCCESS:
            return;
        case VK_ERROR_DEVICE_LOST:
            device.ReportLoss();
        default:
            throw vk::Exception(query_result);
        }
    }

    VkQueryPool GetInnerPool() {
        return *query_pool;
    }

    size_t GetIndex() const {
        return index;
    }

    const std::array<u64, BANK_SIZE>& GetResults() const {
        return host_results;
    }

    size_t next_bank;

private:
    const Device& device;
    Scheduler& scheduler;
    const size_t index;
    vk::QueryPool query_pool;
    bool initialized{};
    /// The fencing thread writes the results (Sync): on lines of their own, away from the
    /// members the GPU thread reads at every report.
    alignas(64) std::array<u64, BANK_SIZE> host_results;
    alignas(64) u64 last_used_tick{};
};

using BaseStreamer = VideoCommon::SimpleStreamer<VideoCommon::HostQueryBase>;

struct HostSyncValues {
    DAddr address;
    size_t size;
    size_t offset;

    static constexpr bool GeneratesBaseBuffer = false;
};

class SamplesStreamer : public BaseStreamer {
public:
    explicit SamplesStreamer(size_t id_, QueryCacheRuntime& runtime_,
                             VideoCore::RasterizerInterface* rasterizer_, TextureCache& texture_cache_, const Device& device_,
                             Scheduler& scheduler_, const MemoryAllocator& memory_allocator_,
                             ComputePassDescriptorQueue& compute_pass_descriptor_queue,
                             DescriptorPool& descriptor_pool)
        : BaseStreamer(id_), texture_cache{texture_cache_}, runtime{runtime_}, rasterizer{rasterizer_}, device{device_},
          scheduler{scheduler_}, memory_allocator{memory_allocator_} {
        current_bank = nullptr;
        current_query = nullptr;
        amend_value = 0;
        accumulation_value = 0;
        queries_prefix_scan_pass.emplace(device, scheduler, descriptor_pool, compute_pass_descriptor_queue);

        const VkBufferCreateInfo buffer_ci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .size = 8,
            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
        };
        accumulation_buffer = memory_allocator.CreateBuffer(buffer_ci, MemoryUsage::DeviceLocal);
        scheduler.RequestOutsideRenderPassOperationContext();
        scheduler.Record([buffer = *accumulation_buffer](vk::CommandBuffer cmdbuf) {
            cmdbuf.FillBuffer(buffer, 0, 8, 0);
        });
    }

    ~SamplesStreamer() = default;

    void StartCounter() override {
        if (has_started) {
            return;
        }

        ReserveHostQuery();

        // Always precise on MoltenVK: Metal's non-precise visibility results are 0 or 1 sample,
        // and The Duskbloods culled anything whose count came back that small (the player's
        // head in front of a lit doorway, the whole player against the sky).
        const bool use_precise = Settings::IsGPULevelHigh() || device.IsMoltenVK();
        scheduler.Record([query_pool = current_query_pool, query_index = current_bank_slot,
                          use_precise](vk::CommandBuffer cmdbuf) {
            cmdbuf.BeginQuery(query_pool, static_cast<u32>(query_index),
                              use_precise ? VK_QUERY_CONTROL_PRECISE_BIT : 0);
        });

        has_started = true;
        if (active_hook) {
            *active_hook = true;
        }
    }

    void PauseCounter() override {
        if (!has_started) {
            return;
        }
        scheduler.Record([query_pool = current_query_pool,
                          query_index = current_bank_slot](vk::CommandBuffer cmdbuf) {
            cmdbuf.EndQuery(query_pool, static_cast<u32>(query_index));
        });
        has_started = false;
        if (active_hook) {
            *active_hook = false;
        }
    }

    void SetActiveHook(bool* hook) noexcept {
        active_hook = hook;
        if (active_hook) {
            *active_hook = has_started;
        }
    }

    [[nodiscard]] bool CanPrunePendingSync() const noexcept {
        return !pending_sync.empty() && !accumulation_since_last_sync;
    }

    std::span<const DAddr> CollectPendingSyncAddrs() {
        sync_addrs_scratch.clear();
        for (const size_t q : pending_sync) {
            const auto* query = GetQuery(q);
            if (True(query->flags & VideoCommon::QueryFlagBits::IsRewritten) ||
                True(query->flags & VideoCommon::QueryFlagBits::IsInvalidated) ||
                True(query->flags & VideoCommon::QueryFlagBits::IsHostSynced)) {
                continue;
            }
            sync_addrs_scratch.push_back(query->guest_address);
        }
        return sync_addrs_scratch;
    }

    void ClearPrunedPendingSync() {
        pending_sync.clear();
        sync_addrs_scratch.clear();
        sync_values_stash[0].clear();
        sync_values_stash[1].clear();
        sync_values_count = 0;
        // Leave current_query intact (mirroring IsTilerQueryDriver); reset accumulation counters
        // cleanly because we only prune when !accumulation_since_last_sync.
        num_slots_used = current_query ? current_query->size_slots : 0;
        first_accumulation_checkpoint = 0;
        last_accumulation_checkpoint = 0;
    }

    void ClearSyncAddrsScratch() {
        sync_addrs_scratch.clear();
    }

    bool PruneIfUnregistered() {
        if (pending_sync.empty()) {
            return true;
        }
        if (accumulation_since_last_sync) {
            return false;
        }
        const auto addrs = CollectPendingSyncAddrs();
        const bool any_registered = !addrs.empty() && runtime.HasRegisteredSamplesSync(addrs);
        sync_addrs_scratch.clear();
        if (!any_registered) {
            ClearPrunedPendingSync();
            return true;
        }
        return false;
    }

    /// Lazy-syncs one or more previously pruned SamplesStreamer queries directly from their still-
    /// referenced SamplesQueryBank slots into BufferCache (Hook A: first HCR, Hook B: CreateBuffer).
    void SyncLazyHostQueries(std::span<VideoCommon::HostQueryBase* const> queries) {
        if (queries.empty()) {
            return;
        }
        const auto driver_id = device.GetDriverID();
        if (IsTilerQueryDriver(driver_id)) {
            return;
        }
        if (cpu_collapsed_since_reset) [[unlikely]] {
            runtime.MarkHcrUsed();
        }
        PauseCounter();
        const bool wait_on_last =
            driver_id == VK_DRIVER_ID_AMD_PROPRIETARY || driver_id == VK_DRIVER_ID_AMD_OPEN_SOURCE;
        std::vector<HostSyncValues> single_slot_syncs;
        std::vector<VideoCommon::HostQueryBase*> multi_slot_queries;
        size_t single_slot_count = 0;
        for (VideoCommon::HostQueryBase* query : queries) {
            if (!query || query->size_slots == 0 ||
                True(query->flags & VideoCommon::QueryFlagBits::IsHostSynced) ||
                True(query->flags & VideoCommon::QueryFlagBits::IsInvalidated) ||
                True(query->flags & VideoCommon::QueryFlagBits::IsRewritten)) {
                continue;
            }
            if (query->size_slots == 1 && query->size_banks == 1) {
                ++single_slot_count;
            } else {
                multi_slot_queries.push_back(query);
            }
        }
        if (single_slot_count == 0 && multi_slot_queries.empty()) {
            return;
        }
        if (single_slot_count > 0) {
            const size_t resolve_idx = ObtainBuffer<true>(single_slot_count);
            const VkBuffer resolve_buf = *buffers[resolve_idx];
            size_t base_offset = 0;
            scheduler.RequestOutsideRenderPassOperationContext();
            for (VideoCommon::HostQueryBase* query : queries) {
                if (!query || query->size_slots != 1 || query->size_banks != 1 ||
                    True(query->flags & VideoCommon::QueryFlagBits::IsHostSynced) ||
                    True(query->flags & VideoCommon::QueryFlagBits::IsInvalidated) ||
                    True(query->flags & VideoCommon::QueryFlagBits::IsRewritten)) {
                    continue;
                }
                auto& bank = bank_pool.GetBank(query->start_bank_id);
                const VkQueryPool query_pool = bank.GetInnerPool();
                const u32 slot = static_cast<u32>(query->start_slot);
                scheduler.Record([slot, base_offset, query_pool,
                                  resolve_buf](vk::CommandBuffer cmdbuf) {
                    cmdbuf.CopyQueryPoolResults(
                        query_pool, slot, 1, resolve_buf, base_offset, SamplesQueryBank::QUERY_SIZE,
                        VK_QUERY_RESULT_WAIT_BIT | VK_QUERY_RESULT_64_BIT);
                });
                query->flags |= VideoCommon::QueryFlagBits::IsHostSynced;
                single_slot_syncs.emplace_back(HostSyncValues{
                    .address = query->guest_address,
                    .size = SamplesQueryBank::QUERY_SIZE,
                    .offset = base_offset,
                });
                base_offset += SamplesQueryBank::QUERY_SIZE;
            }
            if (!single_slot_syncs.empty()) {
                runtime.Barriers(true);
                runtime.template SyncValues<HostSyncValues>(single_slot_syncs, resolve_buf, true);
                runtime.Barriers(false);
            }
        }
        if (!multi_slot_queries.empty()) {
            if (!lazy_accumulation_buffer) {
                const VkBufferCreateInfo buffer_ci = {
                    .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .size = 8,
                    .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                    .queueFamilyIndexCount = 0,
                    .pQueueFamilyIndices = nullptr,
                };
                lazy_accumulation_buffer =
                    memory_allocator.CreateBuffer(buffer_ci, MemoryUsage::DeviceLocal);
            }
            for (VideoCommon::HostQueryBase* query : multi_slot_queries) {
                const size_t total_slots = query->size_slots;
                const size_t resolve_idx = ObtainBuffer<true>(total_slots);
                const size_t intermediary_idx = ObtainBuffer<false>(total_slots);
                const VkBuffer resolve_buf = *buffers[resolve_idx];
                const VkBuffer intermediary_buf = *buffers[intermediary_idx];
                size_t base_offset = 0;
                scheduler.RequestOutsideRenderPassOperationContext();
                ApplyBankOp(query, [&](SamplesQueryBank* bank, size_t start, size_t amount) {
                    const VkQueryPool query_pool = bank->GetInnerPool();
                    scheduler.Record([start, amount, base_offset, query_pool, wait_on_last,
                                      resolve_buf](vk::CommandBuffer cmdbuf) {
                        if (!wait_on_last || amount == 1) {
                            cmdbuf.CopyQueryPoolResults(
                                query_pool, static_cast<u32>(start), static_cast<u32>(amount),
                                resolve_buf, base_offset, SamplesQueryBank::QUERY_SIZE,
                                VK_QUERY_RESULT_WAIT_BIT | VK_QUERY_RESULT_64_BIT);
                        } else {
                            const size_t last = amount - 1;
                            const VkDeviceSize last_offset =
                                base_offset + last * SamplesQueryBank::QUERY_SIZE;
                            cmdbuf.CopyQueryPoolResults(
                                query_pool, static_cast<u32>(start + last), 1, resolve_buf,
                                last_offset, SamplesQueryBank::QUERY_SIZE,
                                VK_QUERY_RESULT_WAIT_BIT | VK_QUERY_RESULT_64_BIT);
                            const VkBufferMemoryBarrier waited_barrier{
                                .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                                .pNext = nullptr,
                                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                .buffer = resolve_buf,
                                .offset = last_offset,
                                .size = SamplesQueryBank::QUERY_SIZE,
                            };
                            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                   VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                                   waited_barrier);
                            cmdbuf.CopyQueryPoolResults(
                                query_pool, static_cast<u32>(start), static_cast<u32>(last),
                                resolve_buf, base_offset, SamplesQueryBank::QUERY_SIZE,
                                VK_QUERY_RESULT_64_BIT);
                        }
                    });
                    base_offset += amount * SamplesQueryBank::QUERY_SIZE;
                });
                queries_prefix_scan_pass->Run(*lazy_accumulation_buffer, intermediary_buf,
                                              resolve_buf, total_slots, 0, total_slots);
                query->flags |= VideoCommon::QueryFlagBits::IsHostSynced;
                std::array<HostSyncValues, 1> sync_val{HostSyncValues{
                    .address = query->guest_address,
                    .size = SamplesQueryBank::QUERY_SIZE,
                    .offset = (total_slots - 1) * SamplesQueryBank::QUERY_SIZE,
                }};
                runtime.Barriers(true);
                runtime.template SyncValues<HostSyncValues>(sync_val, intermediary_buf, true);
                runtime.Barriers(false);
            }
        }
    }

    void ResetCounter() override {
        if (has_started) {
            PauseCounter();
        }
        AbandonCurrentQuery();
        const u64 new_gen = ++cpu_reset_gen;
        cpu_collapsed_since_reset = false;
        std::function<void()> func([this, new_gen] {
            amend_value = 0;
            accumulation_value = 0;
            gpu_reset_gen = new_gen;
        });
        rasterizer->SyncOperation(std::move(func));
        accumulation_since_last_sync = false;
        first_accumulation_checkpoint = (std::min)(first_accumulation_checkpoint, num_slots_used);
        last_accumulation_checkpoint = (std::max)(last_accumulation_checkpoint, num_slots_used);
    }

    // Called at each submission. The running query carries the count across it: a guest's
    // reset-to-report window can span one.
    void CloseCounter() override {
        PauseCounter();
        // A title that counts without resetting or reporting grows the query by a slot at every
        // submission and render pass, and the query keeps every bank it touches alive. Ocarina of
        // Time's title screen and file select reached 16,384 slots over 64 banks, while gameplay
        // windows in Hyrule Field, Kakariko Village, and the Shooting Gallery reach up to 346
        // slots across two banks. Past 4 banks (1,024 slots), drop the count as a reset would.
        static constexpr size_t MaxRunningQuerySlots = 4 * SamplesQueryBank::BANK_SIZE;
        if (current_query && current_query->size_slots > MaxRunningQuerySlots) {
            // It drops a real count. Logged on the 1st, 2nd, 4th, 8th... drop, so a window this
            // long during gameplay doesn't go unnoticed and a title screen doesn't flood the log.
            ++bank_bound_resets;
            if ((bank_bound_resets & (bank_bound_resets - 1)) == 0) {
                LOG_WARNING(Render_Vulkan,
                            "Samples query ran {} slots with no reset or report, dropped its "
                            "count (drop {})",
                            current_query->size_slots, bank_bound_resets);
            }
            ResetCounter();
        }
    }

    bool HasPendingSync() const override {
        return !pending_sync.empty();
    }

    void SyncWrites() override {
        if (sync_values_count == 0) {
            return;
        }

        for (u32 i = 0; i < sync_values_count; i++) {
            if (!sync_values_stash[i].empty()) {
                runtime.template SyncValues<HostSyncValues>(sync_values_stash[i],
                                                            *buffers[resolve_buffers[i]]);
            }
            sync_values_stash[i].clear();
        }

        sync_values_count = 0;
    }

    void PresyncWrites() override {
        if (pending_sync.empty()) {
            return;
        }
        PauseCounter();
        if (cpu_collapsed_since_reset) [[unlikely]] {
            // A prior pruned flush collapsed earlier slots on the CPU into amend_value/carry;
            // drain pending fences once and seed GPU accumulation_buffer so GPU prefix scan
            // starts from the exact accumulated base.
            rasterizer->ReleaseFences(true);
            if (pending_amend_carry != 0 && pending_amend_carry_gen == gpu_reset_gen) {
                amend_value += pending_amend_carry;
            }
            pending_amend_carry = 0;
            const u64 seed_val = amend_value;
            if (seed_val != 0) {
                scheduler.RequestOutsideRenderPassOperationContext();
                scheduler.Record([buffer = *accumulation_buffer, seed_val](vk::CommandBuffer cmdbuf) {
                    cmdbuf.FillBuffer(buffer, 0, sizeof(u32), static_cast<u32>(seed_val));
                    cmdbuf.FillBuffer(buffer, sizeof(u32), sizeof(u32),
                                      static_cast<u32>(seed_val >> 32));
                    static constexpr VkMemoryBarrier barrier{
                        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                        .pNext = nullptr,
                        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                         VK_ACCESS_TRANSFER_READ_BIT,
                    };
                    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                               VK_PIPELINE_STAGE_TRANSFER_BIT,
                                           0, barrier);
                });
                accumulation_buffer_zero = false;
                accumulation_since_last_sync = true;
            }
            cpu_collapsed_since_reset = false;
        }
        const auto driver_id = device.GetDriverID();
        if (IsTilerQueryDriver(driver_id)) {
            pending_sync.clear();
            sync_values_stash[0].clear();
            sync_values_stash[1].clear();
            sync_values_count = 0;
            return;
        }
        sync_values_stash[0].clear();
        sync_values_stash[1].clear();
        sync_values_count = 1;
        sync_values_stash[0].reserve(num_slots_used);
        resolve_buffers.clear();
        size_t resolve_buffer_index = ObtainBuffer<true>(num_slots_used);
        resolve_buffers.push_back(resolve_buffer_index);
        size_t base_offset = 0;
        size_t single_bank_id = ~size_t{0};
        std::pair<size_t, size_t> single_bank_loc{};
        u32 bank_count = 0;
        // AMD's drivers wait on each query of a WAIT_BIT copy separately (3.8 us per query, ~5 ms
        // a frame in Ocarina). Queries complete in order on the queue, so waiting for the newest
        // one is enough before copying the range without the wait.
        const bool wait_on_last =
            driver_id == VK_DRIVER_ID_AMD_PROPRIETARY || driver_id == VK_DRIVER_ID_AMD_OPEN_SOURCE;

        ApplyBanksWideOp<true>(pending_sync, [&](SamplesQueryBank* bank, size_t start,
                                                 size_t amount) {
            size_t bank_id = bank->GetIndex();
            auto& resolve_buffer = buffers[resolve_buffer_index];
            VkQueryPool query_pool = bank->GetInnerPool();
            scheduler.RequestOutsideRenderPassOperationContext();
            scheduler.Record([start, amount, base_offset, query_pool, wait_on_last,
                              buffer = *resolve_buffer](vk::CommandBuffer cmdbuf) {
                if (!wait_on_last || amount == 1) {
                    cmdbuf.CopyQueryPoolResults(
                        query_pool, static_cast<u32>(start), static_cast<u32>(amount), buffer,
                        static_cast<u32>(base_offset), SamplesQueryBank::QUERY_SIZE,
                        VK_QUERY_RESULT_WAIT_BIT | VK_QUERY_RESULT_64_BIT);
                } else {
                    const size_t last = amount - 1;
                    const VkDeviceSize last_offset =
                        base_offset + last * SamplesQueryBank::QUERY_SIZE;
                    cmdbuf.CopyQueryPoolResults(query_pool, static_cast<u32>(start + last), 1,
                                                buffer, last_offset, SamplesQueryBank::QUERY_SIZE,
                                                VK_QUERY_RESULT_WAIT_BIT | VK_QUERY_RESULT_64_BIT);
                    // Orders the unwaited copy after the waited one.
                    const VkBufferMemoryBarrier waited_barrier{
                        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                        .pNext = nullptr,
                        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .buffer = buffer,
                        .offset = last_offset,
                        .size = SamplesQueryBank::QUERY_SIZE,
                    };
                    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, waited_barrier);
                    cmdbuf.CopyQueryPoolResults(
                        query_pool, static_cast<u32>(start), static_cast<u32>(last), buffer,
                        static_cast<u32>(base_offset), SamplesQueryBank::QUERY_SIZE,
                        VK_QUERY_RESULT_64_BIT);
                }
            });
            if (bank_count == 0) {
                single_bank_id = bank_id;
                single_bank_loc = {start, base_offset};
            } else {
                if (bank_count == 1) {
                    offsets_scratch.clear();
                    offsets_scratch[single_bank_id] = single_bank_loc;
                }
                offsets_scratch[bank_id] = {start, base_offset};
            }
            ++bank_count;
            base_offset += amount * SamplesQueryBank::QUERY_SIZE;
        });

        // Convert queries
        bool has_multi_queries = false;
        bool has_chained_queries = false;
        for (auto q : pending_sync) {
            auto* query = GetQuery(q);
            size_t sync_value_slot = 0;
            if (True(query->flags & VideoCommon::QueryFlagBits::IsRewritten)) {
                continue;
            }
            if (True(query->flags & VideoCommon::QueryFlagBits::IsInvalidated)) {
                continue;
            }
            if (query->size_slots > 1 || query->size_banks > 1) {
                has_chained_queries = true;
            }
            if (accumulation_since_last_sync || query->size_slots > 1) {
                if (!has_multi_queries) {
                    has_multi_queries = true;
                    sync_values_count = 2;
                }
                sync_value_slot = 1;
            }
            query->flags |= VideoCommon::QueryFlagBits::IsHostSynced;
            const auto loc_data = (bank_count == 1 && query->start_bank_id == single_bank_id)
                                      ? single_bank_loc
                                      : offsets_scratch[query->start_bank_id];
            sync_values_stash[sync_value_slot].emplace_back(HostSyncValues{
                .address = query->guest_address,
                .size = SamplesQueryBank::QUERY_SIZE,
                .offset =
                    loc_data.second + (query->start_slot - loc_data.first + query->size_slots - 1) *
                                          SamplesQueryBank::QUERY_SIZE,
            });
        }

        if (has_multi_queries) {
            const size_t min_accumulation_limit =
                (std::min)(first_accumulation_checkpoint, num_slots_used);
            const size_t max_accumulation_limit =
                (std::max)(last_accumulation_checkpoint, num_slots_used);
            const size_t intermediary_buffer_index = ObtainBuffer<false>(num_slots_used);
            resolve_buffers.push_back(intermediary_buffer_index);
            const bool reset_clean = min_accumulation_limit == 0 && max_accumulation_limit == 1;
            if (num_slots_used == 1 && reset_clean && !has_chained_queries) {
                const VkBuffer src_buf = *buffers[resolve_buffer_index];
                const VkBuffer dst_buf = *buffers[intermediary_buffer_index];
                const VkBuffer acc_buf = *accumulation_buffer;
                scheduler.RequestOutsideRenderPassOperationContext();
                scheduler.Record([src_buf, dst_buf, acc_buf](vk::CommandBuffer cmdbuf) {
                    static constexpr VkMemoryBarrier copy_barrier{
                        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                        .pNext = nullptr,
                        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                    };
                    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, copy_barrier);
                    const VkBufferCopy copy{0, 0, SamplesQueryBank::QUERY_SIZE};
                    cmdbuf.CopyBuffer(src_buf, dst_buf, vk::Span<VkBufferCopy>(&copy, 1));
                    cmdbuf.CopyBuffer(src_buf, acc_buf, vk::Span<VkBufferCopy>(&copy, 1));
                });
            } else {
                queries_prefix_scan_pass->Run(*accumulation_buffer,
                                              *buffers[intermediary_buffer_index],
                                              *buffers[resolve_buffer_index], num_slots_used,
                                              min_accumulation_limit, max_accumulation_limit);
            }
            accumulation_buffer_zero = false;
        } else if (!accumulation_buffer_zero) {
            scheduler.RequestOutsideRenderPassOperationContext();
            scheduler.Record([buffer = *accumulation_buffer](vk::CommandBuffer cmdbuf) {
                cmdbuf.FillBuffer(buffer, 0, 8, 0);
            });
            accumulation_buffer_zero = true;
        }

        ReplicateCurrentQueryIfNeeded();
        std::function<void()> func([this] { amend_value = accumulation_value; });
        rasterizer->SyncOperation(std::move(func));
        AbandonCurrentQuery();
        num_slots_used = 0;
        first_accumulation_checkpoint = (std::numeric_limits<size_t>::max)();
        last_accumulation_checkpoint = 0;
        accumulation_since_last_sync = has_multi_queries;
        pending_sync.clear();
    }

    size_t WriteCounter(DAddr address, bool has_timestamp, u32 value,
                        [[maybe_unused]] std::optional<u32> subreport) override {
        PauseCounter();
        auto index = BuildQuery();
        auto* new_query = GetQuery(index);
        new_query->guest_address = address;
        new_query->value = 0;
        new_query->flags &= ~VideoCommon::QueryFlagBits::IsOrphan;
        if (has_timestamp) {
            new_query->flags |= VideoCommon::QueryFlagBits::HasTimestamp;
        }
        if (!current_query) {
            new_query->flags |= VideoCommon::QueryFlagBits::IsFinalValueSynced;
            return index;
        }
        new_query->start_bank_id = current_query->start_bank_id;
        new_query->size_banks = current_query->size_banks;
        new_query->start_slot = current_query->start_slot;
        new_query->size_slots = current_query->size_slots;
        ApplyBankOp(new_query, [](SamplesQueryBank* bank, size_t start, size_t amount) {
            bank->AddReference(amount);
        });
        pending_sync.push_back(index);
        pending_flush_queries.push_back(index);
        return index;
    }

    bool HasUnsyncedQueries() const override {
        return !pending_flush_queries.empty();
    }

    void PushUnsyncedQueries() override {
        PauseCounter();
        size_t collapse_replica_id = INVALID_COLLAPSE_ID;
        u64 collapse_gen = 0;
        // When PresyncWrites was pruned (CPU-only occlusion reads, no HCR/BufferCache consumer),
        // collapse current_query here without touching Vulkan or breaking the render pass.
        // Without this collapse, titles that don't call ResetCounter() between reports grow
        // current_query to 1024 slots across 4 banks, hitting MaxRunningQuerySlots drops and
        // making PopUnsyncedQueries re-sync/re-sum 1024 slots per query (2.57B loop iters).
        if (!runtime.IsHcrUsed() && current_query != nullptr && pending_sync.empty() &&
            !pending_flush_queries.empty()) {
            const size_t idx = BuildQuery();
            auto* replica = GetQuery(idx);
            replica->guest_address = 0;
            replica->value = 0;
            replica->flags &= ~VideoCommon::QueryFlagBits::IsOrphan;
            replica->start_bank_id = current_query->start_bank_id;
            replica->size_banks = current_query->size_banks;
            replica->start_slot = current_query->start_slot;
            replica->size_slots = current_query->size_slots;
            ApplyBankOp(replica, [](SamplesQueryBank* bank, size_t start, size_t amount) {
                bank->AddReference(amount);
            });
            pending_flush_queries.push_back(idx);
            collapse_replica_id = idx;
            collapse_gen = cpu_reset_gen;
            AbandonCurrentQuery();
            num_slots_used = 0;
            first_accumulation_checkpoint = (std::numeric_limits<size_t>::max)();
            last_accumulation_checkpoint = 0;
            cpu_collapsed_since_reset = true;
        }
        {
            std::scoped_lock lk(flush_guard);
            pending_flush_sets.emplace_back(std::move(pending_flush_queries));
            pending_flush_meta.push_back(FlushBatchMeta{
                .written_tick = scheduler.CurrentTick(),
                .collapse_replica_id = collapse_replica_id,
                .collapse_gen = collapse_gen,
            });
            // A list the fencing thread is done with, with its capacity: a fence made with
            // reports pending grew a new one from nothing (~2,400 a second at Ocarina's water).
            if (!spare_flush_queries.empty()) {
                pending_flush_queries = std::move(spare_flush_queries.back());
                spare_flush_queries.pop_back();
            } else {
                pending_flush_queries = {};
            }
        }
    }

    void PopUnsyncedQueries() override {
        if (pending_amend_carry != 0) {
            if (pending_amend_carry_gen == gpu_reset_gen) {
                amend_value += pending_amend_carry;
            }
            pending_amend_carry = 0;
        }
        std::vector<size_t> current_flush_queries;
        FlushBatchMeta meta{};
        {
            std::scoped_lock lk(flush_guard);
            current_flush_queries = std::move(pending_flush_sets.front());
            pending_flush_sets.pop_front();
            meta = pending_flush_meta.front();
            pending_flush_meta.pop_front();
        }
        ApplyBanksWideOp<false>(
            current_flush_queries,
            [written_tick = meta.written_tick](SamplesQueryBank* bank, size_t start,
                                               size_t amount) {
                bank->Sync(start, amount, written_tick);
            });
        for (auto q : current_flush_queries) {
            auto* query = GetQuery(q);
            u64 total = 0;
            ApplyBankOp(query, [&total](SamplesQueryBank* bank, size_t start, size_t amount) {
                const auto& results = bank->GetResults();
                for (size_t i = 0; i < amount; i++) {
                    total += results[start + i];
                }
            });
            query->value = total;
            query->flags |= VideoCommon::QueryFlagBits::IsFinalValueSynced;
            if (q != meta.collapse_replica_id) {
                if (const u64 trace = VideoCommon::QueryTrace::Sample(
                        VideoCommon::QueryTrace::Event::HostResult)) {
                    LOG_INFO(Render_Vulkan,
                             "DKB_QUERY host-result n={} device={:#x} stream={} slot={} "
                             "value={:#x} flags={:#x} source=occlusion pre_amend=true",
                             trace, query->guest_address, GetId(), q, query->value,
                             static_cast<u32>(query->flags));
                }
            }
        }
        if (meta.collapse_replica_id != INVALID_COLLAPSE_ID) {
            auto* replica = GetQuery(meta.collapse_replica_id);
            pending_amend_carry = replica->value;
            pending_amend_carry_gen = meta.collapse_gen;
            Free(meta.collapse_replica_id);
        }
        current_flush_queries.clear();
        std::scoped_lock lk(flush_guard);
        if (spare_flush_queries.size() < MaxSpareFlushQueries) {
            spare_flush_queries.push_back(std::move(current_flush_queries));
        }
    }

private:
    template <typename Func>
    void ApplyBankOp(VideoCommon::HostQueryBase* query, Func&& func) {
        bank_pool.ForEachBankOf(*query, std::forward<Func>(func));
    }
    TextureCache& texture_cache;
    template <bool is_ordered, typename Func>
    void ApplyBanksWideOp(std::vector<size_t>& queries, Func&& func) {
        if (queries.empty()) {
            return;
        }
        // Single-bank fast path (zero heap allocation, thread-safe for both GPU & fencing threads).
        const auto* const first_q = GetQuery(queries[0]);
        if (first_q->size_banks == 1 && first_q->size_slots > 0) {
            const size_t bank_id = first_q->start_bank_id;
            auto& bank = bank_pool.GetBank(bank_id);
            const size_t bank_cap = bank.Size();
            size_t min_start = first_q->start_slot;
            size_t max_end =
                first_q->start_slot + (std::min)(bank_cap - first_q->start_slot, first_q->size_slots);
            bool all_same_bank = true;
            for (size_t i = 1; i < queries.size(); ++i) {
                const auto* const q = GetQuery(queries[i]);
                if (q->size_slots == 0) {
                    continue;
                }
                if (q->size_banks != 1 || q->start_bank_id != bank_id) {
                    all_same_bank = false;
                    break;
                }
                const size_t q_amount = (std::min)(bank_cap - q->start_slot, q->size_slots);
                min_start = (std::min)(min_start, q->start_slot);
                max_end = (std::max)(max_end, q->start_slot + q_amount);
            }
            if (all_same_bank) [[likely]] {
                func(&bank, min_start, max_end - min_start);
                return;
            }
        }
        std::conditional_t<is_ordered, std::map<size_t, std::pair<size_t, size_t>>,
                           ::Common::unordered_map<size_t, std::pair<size_t, size_t>>>
            indexer;
        for (auto q : queries) {
            auto* query = GetQuery(q);
            ApplyBankOp(query, [&indexer](SamplesQueryBank* bank, size_t start, size_t amount) {
                auto id_ = bank->GetIndex();
                auto pair = indexer.try_emplace(id_, (std::numeric_limits<size_t>::max)(),
                                                (std::numeric_limits<size_t>::min)());
                auto& current_pair = pair.first->second;
                current_pair.first = (std::min)(current_pair.first, start);
                current_pair.second = (std::max)(current_pair.second, amount + start);
            });
        }
        for (auto& cont : indexer) {
            func(&bank_pool.GetBank(cont.first), cont.second.first,
                 cont.second.second - cont.second.first);
        }
    }

    void ReserveBank() {
        current_bank_id = bank_pool.ReserveBank(
            [this](auto& queue, size_t index) { queue.emplace_back(device, scheduler, index); });
        if (current_bank) {
            current_bank->next_bank = current_bank_id + 1;
        }
        current_bank = &bank_pool.GetBank(current_bank_id);
        current_query_pool = current_bank->GetInnerPool();
    }

    size_t ReserveBankSlot() {
        if (!current_bank || current_bank->IsClosed()) {
            ReserveBank();
        }
        auto [built, index] = current_bank->Reserve();
        current_bank_slot = index;
        return index;
    }

    void ReserveHostQuery() {
        size_t new_slot = ReserveBankSlot();
        current_bank->AddReference(1);
        num_slots_used++;
        if (current_query) {
            size_t bank_id = current_query->start_bank_id;
            size_t banks_set = current_query->size_banks - 1;
            bool found = bank_id == current_bank_id;
            while (!found && banks_set > 0) {
                SamplesQueryBank& some_bank = bank_pool.GetBank(bank_id);
                bank_id = some_bank.next_bank - 1;
                found = bank_id == current_bank_id;
                banks_set--;
            }
            if (!found) {
                current_query->size_banks++;
            }
            current_query->size_slots++;
        } else {
            current_query_id = BuildQuery();
            current_query = GetQuery(current_query_id);
            current_query->start_bank_id = static_cast<u32>(current_bank_id);
            current_query->size_banks = 1;
            current_query->start_slot = new_slot;
            current_query->size_slots = 1;
        }
    }

    void Free(size_t query_id) override {
        std::scoped_lock lk(guard);
        auto* query = GetQuery(query_id);
        ApplyBankOp(query, [](SamplesQueryBank* bank, size_t start, size_t amount) {
            bank->CloseReference(amount);
        });
        ReleaseQuery(query_id);
    }

    void FreeMany(std::span<const size_t> query_ids) override {
        std::scoped_lock lk(guard);
        for (const size_t query_id : query_ids) {
            auto* query = GetQuery(query_id);
            ApplyBankOp(query, [](SamplesQueryBank* bank, size_t start, size_t amount) {
                bank->CloseReference(amount);
            });
            ReleaseQuery(query_id);
        }
    }

    void AbandonCurrentQuery() {
        if (!current_query) {
            return;
        }
        Free(current_query_id);
        current_query = nullptr;
        current_query_id = 0;
    }

    void ReplicateCurrentQueryIfNeeded() {
        if (pending_sync.empty()) {
            return;
        }
        if (!current_query) {
            return;
        }
        auto index = BuildQuery();
        auto* new_query = GetQuery(index);
        new_query->guest_address = 0;
        new_query->value = 0;
        new_query->flags &= ~VideoCommon::QueryFlagBits::IsOrphan;
        new_query->start_bank_id = current_query->start_bank_id;
        new_query->size_banks = current_query->size_banks;
        new_query->start_slot = current_query->start_slot;
        new_query->size_slots = current_query->size_slots;
        ApplyBankOp(new_query, [](SamplesQueryBank* bank, size_t start, size_t amount) {
            bank->AddReference(amount);
        });
        pending_flush_queries.push_back(index);
        std::function<void()> func([this, index] {
            auto* query = GetQuery(index);
            query->value += GetAmendValue();
            SetAccumulationValue(query->value);
            Free(index);
        });
        rasterizer->SyncOperation(std::move(func));
    }

    template <bool is_resolve>
    size_t ObtainBuffer(size_t num_needed) {
        const size_t log_2 = std::max<size_t>(11U, Common::Log2Ceil(num_needed));
        if constexpr (is_resolve) {
            if (resolve_table[log_2] != 0) {
                return resolve_table[log_2] - 1;
            }
        } else {
            if (intermediary_table[log_2] != 0) {
                return intermediary_table[log_2] - 1;
            }
        }
        const VkBufferCreateInfo buffer_ci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .size = SamplesQueryBank::QUERY_SIZE * (1ULL << log_2),
            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
        };
        buffers.emplace_back(memory_allocator.CreateBuffer(buffer_ci, MemoryUsage::DeviceLocal));
        if constexpr (is_resolve) {
            resolve_table[log_2] = buffers.size();
        } else {
            intermediary_table[log_2] = buffers.size();
        }
        return buffers.size() - 1;
    }

    QueryCacheRuntime& runtime;
    VideoCore::RasterizerInterface* rasterizer;
    const Device& device;
    Scheduler& scheduler;
    const MemoryAllocator& memory_allocator;
    VideoCommon::BankPool<SamplesQueryBank> bank_pool;
    std::deque<vk::Buffer> buffers;
    std::array<size_t, 32> resolve_table{};
    std::array<size_t, 32> intermediary_table{};
    vk::Buffer accumulation_buffer;
    vk::Buffer lazy_accumulation_buffer;
    std::array<std::vector<HostSyncValues>, 2> sync_values_stash;
    std::vector<DAddr> sync_addrs_scratch;
    u32 sync_values_count{};
    bool* active_hook{nullptr};
    ::Common::unordered_map<size_t, std::pair<size_t, size_t>> offsets_scratch;
    std::vector<size_t> resolve_buffers;
    bool accumulation_buffer_zero{true};

    // syncing queue
    std::vector<size_t> pending_sync;

    // flush levels
    static constexpr size_t INVALID_COLLAPSE_ID = (std::numeric_limits<size_t>::max)();
    struct FlushBatchMeta {
        u64 written_tick{};
        size_t collapse_replica_id{INVALID_COLLAPSE_ID};
        u64 collapse_gen{};
    };
    std::vector<size_t> pending_flush_queries;
    std::deque<std::vector<size_t>> pending_flush_sets;
    std::deque<FlushBatchMeta> pending_flush_meta; ///< Guarded by flush_guard
    static constexpr size_t MaxSpareFlushQueries = 16;
    std::vector<std::vector<size_t>> spare_flush_queries; ///< Guarded by flush_guard

    // State Machine
    size_t current_bank_slot;
    size_t current_bank_id;
    SamplesQueryBank* current_bank;
    VkQueryPool current_query_pool;
    size_t current_query_id;
    size_t num_slots_used{};
    size_t first_accumulation_checkpoint{};
    size_t last_accumulation_checkpoint{};
    bool accumulation_since_last_sync{};
    bool cpu_collapsed_since_reset{};
    u64 cpu_reset_gen{1};          ///< Recording thread reset generation
    u64 gpu_reset_gen{1};          ///< Fencing thread reset generation
    u64 pending_amend_carry{};     ///< Fencing thread carry from previous collapsed batch
    u64 pending_amend_carry_gen{}; ///< Generation of pending_amend_carry
    VideoCommon::HostQueryBase* current_query;
    bool has_started{};
    u64 bank_bound_resets{}; ///< Counts CloseCounter dropped once a query outgrew the bank bound.
    std::mutex flush_guard;
    std::optional<QueriesPrefixScanPass> queries_prefix_scan_pass;
};

// Transform feedback queries
class TFBQueryBank : public VideoCommon::BankBase {
public:
    static constexpr size_t BANK_SIZE = 1024;
    static constexpr size_t QUERY_SIZE = 4;
    explicit TFBQueryBank(Scheduler& scheduler_, const MemoryAllocator& memory_allocator,
                          size_t index_)
        : BankBase(BANK_SIZE), scheduler{scheduler_}, index{index_} {
        const VkBufferCreateInfo buffer_ci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .size = QUERY_SIZE * BANK_SIZE,
            .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
        };
        buffer = memory_allocator.CreateBuffer(buffer_ci, MemoryUsage::DeviceLocal);
    }

    ~TFBQueryBank() = default;

    void Reset() override {
        ASSERT(References() == 0);
        VideoCommon::BankBase::Reset();
    }

    void AddReference(size_t how_many = 1) {
        BankBase::AddReference(how_many);
        last_used_tick = scheduler.CurrentTick();
    }

    [[nodiscard]] bool IsDead() const {
        return BankBase::IsDead() && scheduler.IsFree(last_used_tick);
    }

    void Sync(StagingBufferRef& stagging_buffer, size_t extra_offset, size_t start, size_t size) {
        scheduler.RequestOutsideRenderPassOperationContext();
        Scheduler::CountCopy();
        scheduler.Record([this, dst_buffer = stagging_buffer.buffer, extra_offset, start,
                          size](vk::CommandBuffer cmdbuf) {
            std::array<VkBufferCopy, 1> copy{VkBufferCopy{
                .srcOffset = start * QUERY_SIZE,
                .dstOffset = extra_offset,
                .size = size * QUERY_SIZE,
            }};
            cmdbuf.CopyBuffer(*buffer, dst_buffer, copy);
        });
    }

    size_t GetIndex() const {
        return index;
    }

    VkBuffer GetBuffer() const {
        return *buffer;
    }

private:
    Scheduler& scheduler;
    const size_t index;
    vk::Buffer buffer;
    u64 last_used_tick{};
};

class PrimitivesSucceededStreamer;

class TFBCounterStreamer : public BaseStreamer {
public:
    explicit TFBCounterStreamer(size_t id_, QueryCacheRuntime& runtime_, const Device& device_,
                                Scheduler& scheduler_, const MemoryAllocator& memory_allocator_,
                                StagingBufferPool& staging_pool_)
        : BaseStreamer(id_), runtime{runtime_}, device{device_}, scheduler{scheduler_},
          memory_allocator{memory_allocator_}, staging_pool{staging_pool_} {
        buffers_count = 0;
        current_bank = nullptr;
        counter_buffers.fill(VK_NULL_HANDLE);
        offsets.fill(0);
        last_queries.fill(0);
        last_queries_stride.fill(1);
        stream_to_slot.fill(INVALID_SLOT);
        VkBufferUsageFlags counter_buffer_usage =
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (device.IsExtTransformFeedbackSupported()) {
            counter_buffer_usage |= VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_COUNTER_BUFFER_BIT_EXT;
        }
        const VkBufferCreateInfo buffer_ci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .size = TFBQueryBank::QUERY_SIZE * NUM_STREAMS,
            .usage = counter_buffer_usage,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
        };

        counters_buffer = memory_allocator.CreateBuffer(buffer_ci, MemoryUsage::DeviceLocal);
        for (auto& c : counter_buffers) {
            c = *counters_buffer;
        }
        size_t base_offset = 0;
        for (auto& o : offsets) {
            o = base_offset;
            base_offset += TFBQueryBank::QUERY_SIZE;
        }
    }

    ~TFBCounterStreamer() = default;

    void StartCounter() override {
        if (!device.IsExtTransformFeedbackSupported()) {
            return;
        }
        FlushBeginTFB();
        has_started = true;
    }

    void PauseCounter() override {
        CloseCounter();
    }

    void ResetCounter() override {
        CloseCounter();
    }

    void CloseCounter() override {
        if (has_flushed_end_pending) {
            if (scheduler.IsRenderPassActive()) {
                FlushEndTFB();
            }
        }
        runtime.View3DRegs([this](Maxwell3D& maxwell3d) {
            if (maxwell3d.regs.transform_feedback_enabled == 0) {
                streams_mask = 0;
                has_started = false;
            }
        });
    }

    bool HasPendingSync() const override {
        return !pending_sync.empty();
    }

    void SyncWrites() override {
        CloseCounter();
        ::Common::unordered_map<size_t, std::vector<HostSyncValues>> sync_values_stash;
        for (auto q : pending_sync) {
            auto* query = GetQuery(q);
            if (True(query->flags & VideoCommon::QueryFlagBits::IsRewritten)) {
                continue;
            }
            if (True(query->flags & VideoCommon::QueryFlagBits::IsInvalidated)) {
                continue;
            }
            query->flags |= VideoCommon::QueryFlagBits::IsHostSynced;
            sync_values_stash.try_emplace(query->start_bank_id);
            sync_values_stash[query->start_bank_id].emplace_back(HostSyncValues{
                .address = query->guest_address,
                .size = TFBQueryBank::QUERY_SIZE,
                .offset = query->start_slot * TFBQueryBank::QUERY_SIZE,
            });
        }
        for (auto& p : sync_values_stash) {
            auto& bank = bank_pool.GetBank(p.first);
            runtime.template SyncValues<HostSyncValues>(p.second, bank.GetBuffer());
        }
        pending_sync.clear();
    }

    size_t WriteCounter(DAddr address, bool has_timestamp, u32 value,
                        std::optional<u32> subreport_) override {
        auto index = BuildQuery();
        auto* new_query = GetQuery(index);
        new_query->guest_address = address;
        new_query->value = 0;
        new_query->flags &= ~VideoCommon::QueryFlagBits::IsOrphan;
        if (has_timestamp) {
            new_query->flags |= VideoCommon::QueryFlagBits::HasTimestamp;
        }
        if (!device.IsExtTransformFeedbackSupported()) {
            new_query->flags |= VideoCommon::QueryFlagBits::IsFinalValueSynced;
            return index;
        }
        if (!subreport_) {
            new_query->flags |= VideoCommon::QueryFlagBits::IsFinalValueSynced;
            return index;
        }
        const size_t subreport = static_cast<size_t>(*subreport_);
        if (subreport >= NUM_STREAMS) {
            new_query->flags |= VideoCommon::QueryFlagBits::IsFinalValueSynced;
            return index;
        }
        last_queries[subreport] = address;
        if ((streams_mask & (1ULL << subreport)) == 0) {
            new_query->flags |= VideoCommon::QueryFlagBits::IsFinalValueSynced;
            return index;
        }
        const size_t slot = stream_to_slot[subreport];
        if (slot >= NUM_STREAMS) {
            new_query->flags |= VideoCommon::QueryFlagBits::IsFinalValueSynced;
            return index;
        }

        scheduler.RequestOutsideRenderPassOperationContext();
        CloseCounter();
        auto [bank_slot, data_slot] = ProduceCounterBuffer(slot);
        new_query->start_bank_id = static_cast<u32>(bank_slot);
        new_query->size_banks = 1;
        new_query->start_slot = static_cast<u32>(data_slot);
        new_query->size_slots = 1;
        pending_sync.push_back(index);
        pending_flush_queries.push_back(index);
        return index;
    }

    std::optional<std::pair<DAddr, size_t>> GetLastQueryStream(size_t stream) {
        if (stream >= NUM_STREAMS) {
            return std::nullopt;
        }
        if (last_queries[stream] != 0) {
            std::pair<DAddr, size_t> result(last_queries[stream], last_queries_stride[stream]);
            return result;
        }
        return std::nullopt;
    }

    Maxwell3D::Regs::PrimitiveTopology GetOutputTopology() const {
        return out_topology;
    }

    u32 GetPatchVertices() const {
        return patch_vertices;
    }

    bool HasUnsyncedQueries() const override {
        return !pending_flush_queries.empty();
    }

    void PushUnsyncedQueries() override {
        CloseCounter();
        auto staging_ref = staging_pool.Request(
            pending_flush_queries.size() * TFBQueryBank::QUERY_SIZE, MemoryUsage::Download, true);
        size_t offset_base = staging_ref.offset;
        for (auto q : pending_flush_queries) {
            auto* query = GetQuery(q);
            auto& bank = bank_pool.GetBank(query->start_bank_id);
            bank.Sync(staging_ref, offset_base, query->start_slot, 1);
            offset_base += TFBQueryBank::QUERY_SIZE;
            bank.CloseReference();
        }
        static constexpr VkMemoryBarrier WRITE_BARRIER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        };
        scheduler.RequestOutsideRenderPassOperationContext();
        scheduler.Record([](vk::CommandBuffer cmdbuf) {
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   vk::PIPELINE_STAGE_HOST, 0, WRITE_BARRIER);
        });

        std::scoped_lock lk(flush_guard);
        for (auto& str : free_queue) {
            staging_pool.FreeDeferred(str);
        }
        free_queue.clear();
        download_buffers.emplace_back(staging_ref);
        pending_flush_sets.emplace_back(std::move(pending_flush_queries));
    }

    void PopUnsyncedQueries() override {
        StagingBufferRef staging_ref;
        std::vector<size_t> flushed_queries;
        {
            std::scoped_lock lk(flush_guard);
            staging_ref = download_buffers.front();
            flushed_queries = std::move(pending_flush_sets.front());
            download_buffers.pop_front();
            pending_flush_sets.pop_front();
        }

        size_t offset_base = staging_ref.offset;
        for (auto q : flushed_queries) {
            auto* query = GetQuery(q);
            u32 result = 0;
            std::memcpy(&result, staging_ref.mapped_span.data() + offset_base, sizeof(u32));
            query->value = static_cast<u64>(result);
            query->flags |= VideoCommon::QueryFlagBits::IsFinalValueSynced;
            if (const u64 trace =
                    VideoCommon::QueryTrace::Sample(VideoCommon::QueryTrace::Event::HostResult)) {
                LOG_INFO(Render_Vulkan,
                         "DKB_QUERY host-result n={} device={:#x} stream={} slot={} "
                         "value={:#x} flags={:#x} source=transform-feedback pre_amend=true",
                         trace, query->guest_address, GetId(), q, query->value,
                         static_cast<u32>(query->flags));
            }
            offset_base += TFBQueryBank::QUERY_SIZE;
        }

        {
            std::scoped_lock lk(flush_guard);
            free_queue.emplace_back(staging_ref);
        }
    }

private:
    void FlushBeginTFB() {
        if (!device.IsExtTransformFeedbackSupported()) [[unlikely]] {
            return;
        }
        if (has_flushed_end_pending) [[unlikely]] {
            return;
        }
        has_flushed_end_pending = true;
        scheduler.NoteTransformFeedbackUsed();
        // Refresh buffers state before beginning transform feedback so counters are up-to-date
        UpdateBuffers();
        if (!has_started || buffers_count == 0) {
            // No counter buffers available: begin without counters
            scheduler.Record([](vk::CommandBuffer cmdbuf) {
                cmdbuf.BeginTransformFeedbackEXT(0, 0, nullptr, nullptr);
            });
            return;
        }
        static constexpr VkMemoryBarrier COUNTER_RESUME_BARRIER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT,
            .dstAccessMask = VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_READ_BIT_EXT,
        };
        scheduler.Record([this, total = static_cast<u32>(buffers_count)](vk::CommandBuffer cmdbuf) {
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT,
                                   VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT, 0,
                                   COUNTER_RESUME_BARRIER);
            cmdbuf.BeginTransformFeedbackEXT(0, total, counter_buffers.data(), offsets.data());
        });
    }

    void FlushEndTFB() {
        if (!device.IsExtTransformFeedbackSupported()) [[unlikely]] {
            return;
        }
        if (!has_flushed_end_pending) [[unlikely]] {
            UNREACHABLE();
            return;
        }
        has_flushed_end_pending = false;

        if (buffers_count == 0) {
            LOG_DEBUG(Render_Vulkan, "EndTransformFeedbackEXT called with no counters (buffers_count=0)");
            scheduler.Record([](vk::CommandBuffer cmdbuf) {
                cmdbuf.EndTransformFeedbackEXT(0, 0, nullptr, nullptr);
            });
        } else {
            LOG_DEBUG(Render_Vulkan, "EndTransformFeedbackEXT called with counters (buffers_count={})", buffers_count);
            scheduler.Record([this,
                              total = static_cast<u32>(buffers_count)](vk::CommandBuffer cmdbuf) {
                cmdbuf.EndTransformFeedbackEXT(0, total, counter_buffers.data(), offsets.data());
            });
        }
    }

    void UpdateBuffers() {
        last_queries.fill(0);
        last_queries_stride.fill(1);
        stream_to_slot.fill(INVALID_SLOT);
        streams_mask = 0; // reset previously recorded streams
        runtime.View3DRegs([this](Maxwell3D& maxwell3d) {
            buffers_count = 0;
            out_topology = maxwell3d.draw_manager.draw_state.topology;
            patch_vertices = (std::max)(maxwell3d.regs.patch_vertices, 1U);
            if (out_topology == Maxwell3D::Regs::PrimitiveTopology::Patches) {
                switch (maxwell3d.regs.tessellation.params.output_primitives.Value()) {
                case Maxwell3D::Regs::Tessellation::OutputPrimitives::Points:
                    out_topology = Maxwell3D::Regs::PrimitiveTopology::Points;
                    break;
                case Maxwell3D::Regs::Tessellation::OutputPrimitives::Lines:
                    out_topology = Maxwell3D::Regs::PrimitiveTopology::LineStrip;
                    break;
                case Maxwell3D::Regs::Tessellation::OutputPrimitives::Triangles_CW:
                case Maxwell3D::Regs::Tessellation::OutputPrimitives::Triangles_CCW:
                    out_topology = Maxwell3D::Regs::PrimitiveTopology::TriangleStrip;
                    break;
                }
            }
            for (size_t i = 0; i < Maxwell3D::Regs::NumTransformFeedbackBuffers; i++) {
                const auto& tf = maxwell3d.regs.transform_feedback;
                if (tf.buffers[i].enable == 0) {
                    continue;
                }
                buffers_count = std::max<size_t>(buffers_count, i + 1);
                const size_t stream = tf.controls[i].stream;
                if (stream >= last_queries_stride.size()) {
                    LOG_WARNING(Render_Vulkan, "TransformFeedback stream {} out of range", stream);
                    continue;
                }
                if ((streams_mask & (1ULL << stream)) != 0) {
                    continue;
                }
                last_queries_stride[stream] = tf.controls[i].stride;
                stream_to_slot[stream] = i;
                streams_mask |= 1ULL << stream;
            }
        });
    }

    std::pair<size_t, size_t> ProduceCounterBuffer(size_t slot_index) {
        if (current_bank == nullptr || current_bank->IsClosed()) {
            current_bank_id = bank_pool.ReserveBank([this](auto& queue, size_t index) {
                queue.emplace_back(scheduler, memory_allocator, index);
            });
            current_bank = &bank_pool.GetBank(current_bank_id);
        }
        auto [dont_care, other] = current_bank->Reserve();
        const size_t slot = other; // workaround to compile bug.
        current_bank->AddReference();

        static constexpr VkMemoryBarrier READ_BARRIER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        };
        static constexpr VkMemoryBarrier WRITE_BARRIER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT,
        };
        scheduler.RequestOutsideRenderPassOperationContext();
        Scheduler::CountCopy();
        scheduler.Record([dst_buffer = current_bank->GetBuffer(),
                          src_buffer = counter_buffers[slot_index],
                          src_offset = offsets[slot_index],
                          slot](vk::CommandBuffer cmdbuf) {
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT, 0, READ_BARRIER);
            std::array<VkBufferCopy, 1> copy{VkBufferCopy{
                .srcOffset = src_offset,
                .dstOffset = slot * TFBQueryBank::QUERY_SIZE,
                .size = TFBQueryBank::QUERY_SIZE,
            }};
            cmdbuf.CopyBuffer(src_buffer, dst_buffer, copy);
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   0, WRITE_BARRIER);
        });
        return {current_bank_id, slot};
    }

    friend class PrimitivesSucceededStreamer;

    static constexpr size_t NUM_STREAMS = 4;
    static constexpr size_t INVALID_SLOT = NUM_STREAMS;

    QueryCacheRuntime& runtime;
    const Device& device;
    Scheduler& scheduler;
    const MemoryAllocator& memory_allocator;
    StagingBufferPool& staging_pool;
    VideoCommon::BankPool<TFBQueryBank> bank_pool;
    size_t current_bank_id;
    TFBQueryBank* current_bank;
    vk::Buffer counters_buffer;

    // syncing queue
    std::vector<size_t> pending_sync;

    // flush levels
    std::vector<size_t> pending_flush_queries;
    std::deque<StagingBufferRef> download_buffers;
    std::deque<std::vector<size_t>> pending_flush_sets;
    std::vector<StagingBufferRef> free_queue;
    std::mutex flush_guard;

    // state machine
    bool has_started{};
    bool has_flushed_end_pending{};
    size_t buffers_count{};
    std::array<VkBuffer, NUM_STREAMS> counter_buffers{};
    std::array<VkDeviceSize, NUM_STREAMS> offsets{};
    std::array<DAddr, NUM_STREAMS> last_queries;
    std::array<size_t, NUM_STREAMS> last_queries_stride;
    std::array<size_t, NUM_STREAMS> stream_to_slot;
    Maxwell3D::Regs::PrimitiveTopology out_topology;
    u32 patch_vertices{1};
    u64 streams_mask;
};

class PrimitivesQueryBase : public VideoCommon::QueryBase {
public:
    // Default constructor
    PrimitivesQueryBase()
        : VideoCommon::QueryBase(0, VideoCommon::QueryFlagBits::IsHostManaged, 0) {}

    // Parameterized constructor
    PrimitivesQueryBase(bool has_timestamp, DAddr address)
        : VideoCommon::QueryBase(address, VideoCommon::QueryFlagBits::IsHostManaged, 0) {
        if (has_timestamp) {
            flags |= VideoCommon::QueryFlagBits::HasTimestamp;
        }
    }

    u64 stride{};
    DAddr dependant_address{};
    Maxwell3D::Regs::PrimitiveTopology topology{Maxwell3D::Regs::PrimitiveTopology::Points};
    u32 patch_vertices{1};
    size_t dependant_index{};
    bool dependant_manage{};
};

class PrimitivesSucceededStreamer : public VideoCommon::SimpleStreamer<PrimitivesQueryBase> {
public:
    explicit PrimitivesSucceededStreamer(size_t id_, QueryCacheRuntime& runtime_,
                                         TFBCounterStreamer& tfb_streamer_,
                                         Tegra::MaxwellDeviceMemoryManager& device_memory_)
        : VideoCommon::SimpleStreamer<PrimitivesQueryBase>(id_), runtime{runtime_},
          tfb_streamer{tfb_streamer_}, device_memory{device_memory_} {
        MakeDependent(&tfb_streamer);
    }

    ~PrimitivesSucceededStreamer() = default;

    void ResetCounter() override {
        tfb_streamer.ResetCounter();
    }

    size_t WriteCounter(DAddr address, bool has_timestamp, u32 value,
                        std::optional<u32> subreport_) override {
        auto index = BuildQuery();
        auto* new_query = GetQuery(index);
        new_query->guest_address = address;
        new_query->value = 0;
        if (has_timestamp) {
            new_query->flags |= VideoCommon::QueryFlagBits::HasTimestamp;
        }
        if (!subreport_) {
            new_query->flags |= VideoCommon::QueryFlagBits::IsFinalValueSynced;
            return index;
        }
        const size_t subreport = static_cast<size_t>(*subreport_);
        auto dependant_address_opt = tfb_streamer.GetLastQueryStream(subreport);
        bool must_manage_dependance = false;
        new_query->topology = tfb_streamer.GetOutputTopology();
        new_query->patch_vertices = tfb_streamer.GetPatchVertices();
        if (dependant_address_opt) {
            auto [dep_address, stride] = *dependant_address_opt;
            new_query->dependant_address = dep_address;
            new_query->stride = stride;
        } else {
            new_query->dependant_index =
                tfb_streamer.WriteCounter(address, has_timestamp, value, subreport_);
            auto* dependant_query = tfb_streamer.GetQuery(new_query->dependant_index);
            dependant_query->flags |= VideoCommon::QueryFlagBits::IsInvalidated;
            must_manage_dependance = true;
            if (True(dependant_query->flags & VideoCommon::QueryFlagBits::IsFinalValueSynced)) {
                new_query->value = 0;
                new_query->flags |= VideoCommon::QueryFlagBits::IsFinalValueSynced;
                if (must_manage_dependance) {
                    tfb_streamer.Free(new_query->dependant_index);
                }
                return index;
            }
            new_query->stride = 1;
            runtime.View3DRegs([new_query, subreport](Maxwell3D& maxwell3d) {
                new_query->patch_vertices = (std::max)(maxwell3d.regs.patch_vertices, 1U);
                for (size_t i = 0; i < Maxwell3D::Regs::NumTransformFeedbackBuffers; i++) {
                    const auto& tf = maxwell3d.regs.transform_feedback;
                    if (tf.buffers[i].enable == 0) {
                        continue;
                    }
                    if (tf.controls[i].stream != subreport) {
                        continue;
                    }
                    new_query->stride = tf.controls[i].stride;
                    break;
                }
            });
        }

        new_query->dependant_manage = must_manage_dependance;
        pending_flush_queries.push_back(index);
        return index;
    }

    bool HasUnsyncedQueries() const override {
        return !pending_flush_queries.empty();
    }

    void PushUnsyncedQueries() override {
        std::scoped_lock lk(flush_guard);
        pending_flush_sets.emplace_back(std::move(pending_flush_queries));
        pending_flush_queries.clear();
    }

    void PopUnsyncedQueries() override {
        std::vector<size_t> flushed_queries;
        {
            std::scoped_lock lk(flush_guard);
            flushed_queries = std::move(pending_flush_sets.front());
            pending_flush_sets.pop_front();
        }

        for (auto q : flushed_queries) {
            auto* query = GetQuery(q);
            if (True(query->flags & VideoCommon::QueryFlagBits::IsFinalValueSynced)) {
                continue;
            }

            query->flags |= VideoCommon::QueryFlagBits::IsFinalValueSynced;
            u64 num_vertices = 0;
            // Protect against stride == 0 (avoid divide-by-zero). Use fallback stride=1 and warn.
            u64 safe_stride = query->stride == 0 ? 1 : query->stride;
            if (query->stride == 0) {
                LOG_WARNING(Render_Vulkan, "TransformFeedback query has stride 0; using 1 to avoid div-by-zero (addr={:#x})", query->dependant_address);
            }
            if (query->dependant_manage) {
                auto* dependant_query = tfb_streamer.GetQuery(query->dependant_index);
                num_vertices = dependant_query->value / safe_stride;
                tfb_streamer.Free(query->dependant_index);
            } else {
                u8* pointer = device_memory.GetPointer<u8>(query->dependant_address);
                if (pointer != nullptr) {
                    u32 result;
                    std::memcpy(&result, pointer, sizeof(u32));
                    num_vertices = static_cast<u64>(result) / safe_stride;
                }
            }
            query->value = [&]() -> u64 {
                const auto saturating_subtract = [](u64 value, u64 amount) {
                    return value > amount ? value - amount : 0;
                };
                switch (query->topology) {
                case Maxwell3D::Regs::PrimitiveTopology::Points:
                    return num_vertices;
                case Maxwell3D::Regs::PrimitiveTopology::Lines:
                    return num_vertices / 2;
                case Maxwell3D::Regs::PrimitiveTopology::LineLoop:
                    return num_vertices > 1 ? num_vertices : 0;
                case Maxwell3D::Regs::PrimitiveTopology::LineStrip:
                    return saturating_subtract(num_vertices, 1);
                case Maxwell3D::Regs::PrimitiveTopology::LinesAdjacency:
                    return num_vertices / 4;
                case Maxwell3D::Regs::PrimitiveTopology::LineStripAdjacency:
                    return saturating_subtract(num_vertices, 3);
                case Maxwell3D::Regs::PrimitiveTopology::Triangles:
                    return num_vertices / 3;
                case Maxwell3D::Regs::PrimitiveTopology::TrianglesAdjacency:
                    return num_vertices / 6;
                case Maxwell3D::Regs::PrimitiveTopology::TriangleFan:
                case Maxwell3D::Regs::PrimitiveTopology::TriangleStrip:
                    return saturating_subtract(num_vertices, 2);
                case Maxwell3D::Regs::PrimitiveTopology::TriangleStripAdjacency:
                    return num_vertices > 4 ? (num_vertices - 4) / 2 : 0;
                case Maxwell3D::Regs::PrimitiveTopology::Quads:
                    return num_vertices / 4;
                case Maxwell3D::Regs::PrimitiveTopology::QuadStrip:
                    return num_vertices > 2 ? (num_vertices - 2) / 2 : 0;
                case Maxwell3D::Regs::PrimitiveTopology::Polygon:
                    return num_vertices >= 3 ? 1U : 0U;
                case Maxwell3D::Regs::PrimitiveTopology::Patches:
                    return num_vertices / std::max<u64>(query->patch_vertices, 1U);
                default:
                    return num_vertices;
                }
            }();
        }
    }

private:
    QueryCacheRuntime& runtime;
    TFBCounterStreamer& tfb_streamer;
    Tegra::MaxwellDeviceMemoryManager& device_memory;

    // syncing queue
    std::vector<size_t> pending_sync;

    // flush levels
    std::vector<size_t> pending_flush_queries;
    std::deque<std::vector<size_t>> pending_flush_sets;
    std::mutex flush_guard;
};

} // namespace

struct QueryCacheRuntimeImpl {
    QueryCacheRuntimeImpl(QueryCacheRuntime& runtime, VideoCore::RasterizerInterface* rasterizer_, Tegra::MaxwellDeviceMemoryManager& device_memory_, Vulkan::BufferCache& buffer_cache_, const Device& device_, const MemoryAllocator& memory_allocator_, Scheduler& scheduler_, StagingBufferPool& staging_pool_, ComputePassDescriptorQueue& compute_pass_descriptor_queue, DescriptorPool& descriptor_pool, TextureCache& texture_cache_)
        : rasterizer{rasterizer_}, device_memory{device_memory_}, buffer_cache{buffer_cache_}
        , device{device_}, memory_allocator{memory_allocator_}, scheduler{scheduler_}
        , staging_pool{staging_pool_}, guest_streamer(0, runtime)
        , sample_streamer(size_t(QueryType::ZPassPixelCount64), runtime, rasterizer, texture_cache_, device, scheduler, memory_allocator, compute_pass_descriptor_queue, descriptor_pool)
        , tfb_streamer(size_t(QueryType::StreamingByteCount), runtime, device, scheduler, memory_allocator, staging_pool)
        , primitives_succeeded_streamer(size_t(QueryType::StreamingPrimitivesSucceeded), runtime, tfb_streamer, device_memory_)
        , primitives_needed_minus_succeeded_streamer(size_t(QueryType::StreamingPrimitivesNeededMinusSucceeded), runtime, 0u)
        , hcr_setup{}, hcr_is_set{}, is_hcr_running{}, maxwell3d{} {

        hcr_setup.sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
        hcr_setup.pNext = nullptr;
        hcr_setup.flags = 0;

        VkBufferUsageFlags hcr_buffer_usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        if (device.IsExtConditionalRendering()) {
            conditional_resolve_pass.emplace(device, scheduler, descriptor_pool, compute_pass_descriptor_queue);
            hcr_buffer_usage |= VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT;
        }

        const VkBufferCreateInfo buffer_ci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .size = sizeof(u32),
            .usage = hcr_buffer_usage,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
        };
        hcr_resolve_buffer = memory_allocator.CreateBuffer(buffer_ci, MemoryUsage::DeviceLocal);
    }

    VideoCore::RasterizerInterface* rasterizer;
    Tegra::MaxwellDeviceMemoryManager& device_memory;
    Vulkan::BufferCache& buffer_cache;

    const Device& device;
    const MemoryAllocator& memory_allocator;
    Scheduler& scheduler;
    StagingBufferPool& staging_pool;

    // Streamers
    VideoCommon::GuestStreamer<QueryCacheParams> guest_streamer;
    SamplesStreamer sample_streamer;
    TFBCounterStreamer tfb_streamer;
    PrimitivesSucceededStreamer primitives_succeeded_streamer;
    VideoCommon::StubStreamer<QueryCacheParams> primitives_needed_minus_succeeded_streamer;

    std::vector<std::pair<DAddr, DAddr>> little_cache;
    std::vector<std::pair<VkBuffer, VkDeviceSize>> buffers_to_upload_to;
    std::vector<size_t> redirect_cache;
    std::vector<std::vector<VkBufferCopy>> copies_setup;
    std::vector<VideoCommon::SyncValuesStruct> filtered_sync_values;
    std::vector<HostSyncValues> filtered_host_sync_values;

    // Host conditional rendering data
    std::optional<ConditionalRenderingResolvePass> conditional_resolve_pass;
    vk::Buffer hcr_resolve_buffer;
    VkConditionalRenderingBeginInfoEXT hcr_setup;
    VkBuffer hcr_buffer;
    size_t hcr_offset;
    bool hcr_is_set;
    bool is_hcr_running;
    bool hcr_ever_used{false};
    bool* hcr_active_hook{nullptr};

    // maxwell3d
    Maxwell3D* maxwell3d;

    // Coalesced WFI post-barrier state (WaitForIdle + NotifyWFI).
    VkPipelineStageFlags pending_wfi_flags{};
    bool coalesced_wfi_recorded{};
    bool wfi_clean_before_sync{};
};

QueryCacheRuntime::QueryCacheRuntime(VideoCore::RasterizerInterface* rasterizer, Tegra::MaxwellDeviceMemoryManager& device_memory_, Vulkan::BufferCache& buffer_cache_, const Device& device_, const MemoryAllocator& memory_allocator_, Scheduler& scheduler_, StagingBufferPool& staging_pool_, ComputePassDescriptorQueue& compute_pass_descriptor_queue, DescriptorPool& descriptor_pool, TextureCache& texture_cache_) {
    impl = std::make_unique<QueryCacheRuntimeImpl>(
        *this, rasterizer, device_memory_, buffer_cache_, device_, memory_allocator_, scheduler_,
        staging_pool_, compute_pass_descriptor_queue, descriptor_pool, texture_cache_);
}

void QueryCacheRuntime::Bind3DEngine(Maxwell3D* maxwell3d) {
    impl->maxwell3d = maxwell3d;
}

void QueryCacheRuntime::ClearDeferredQueryWfi() {
    impl->scheduler.ClearDeferredQueryWfi();
}

bool QueryCacheRuntime::TryDeferWfiInRenderPass() {
    static const bool opt_defer_rp_wfi = [] {
        const char* value = std::getenv("EDEN_NX2_OPT_DEFER_RP_WFI");
        return value == nullptr || value[0] != '0';
    }();
    if (!opt_defer_rp_wfi || !impl->scheduler.IsRenderPassActive() ||
        impl->scheduler.RenderPassHasStores()) {
        return false;
    }
    VkPipelineStageFlags flags =
        VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT |
        VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_TESSELLATION_CONTROL_SHADER_BIT |
        VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT |
        VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    if (impl->device.IsExtTransformFeedbackSupported()) {
        flags |= VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT;
    }
    impl->scheduler.DeferWfi(flags, true);
    return true;
}

template <typename Func>
void QueryCacheRuntime::View3DRegs(Func&& func) {
    if (impl->maxwell3d) {
        func(*impl->maxwell3d);
    }
}

void QueryCacheRuntime::SetFastStateHooks(bool* hcr_active_hook,
                                          bool* zpass_active_hook) noexcept {
    impl->hcr_active_hook = hcr_active_hook;
    if (impl->hcr_active_hook) {
        *impl->hcr_active_hook = impl->hcr_is_set;
    }
    impl->sample_streamer.SetActiveHook(zpass_active_hook);
}

void QueryCacheRuntime::MarkHcrUsed() noexcept {
    impl->hcr_ever_used = true;
}

bool QueryCacheRuntime::IsHcrUsed() const noexcept {
    return impl->hcr_ever_used;
}

void QueryCacheRuntime::SyncSingleHostQueryForHcr(VideoCommon::QueryBase* query) {
    if (!query) {
        return;
    }
    impl->hcr_ever_used = true;
    auto* host_query = static_cast<VideoCommon::HostQueryBase*>(query);
    const std::array<VideoCommon::HostQueryBase*, 1> batch{host_query};
    impl->sample_streamer.SyncLazyHostQueries(batch);
}

void QueryCacheRuntime::SyncHostQueriesOnBufferCreated(
    std::span<VideoCommon::HostQueryBase* const> queries) {
    impl->sample_streamer.SyncLazyHostQueries(queries);
}

void QueryCacheRuntime::EndHostConditionalRendering() {
    PauseHostConditionalRendering();
    impl->hcr_is_set = false;
    if (impl->hcr_active_hook) {
        *impl->hcr_active_hook = false;
    }
    impl->is_hcr_running = false;
    impl->hcr_buffer = VkBuffer{};
    impl->hcr_offset = 0;
}

void QueryCacheRuntime::PauseHostConditionalRendering() {
    if (!impl->hcr_is_set) {
        return;
    }
    if (impl->is_hcr_running) {
        impl->scheduler.Record(
            [](vk::CommandBuffer cmdbuf) { cmdbuf.EndConditionalRenderingEXT(); });
    }
    impl->is_hcr_running = false;
}

void QueryCacheRuntime::ResumeHostConditionalRendering() {
    if (!impl->hcr_is_set) {
        return;
    }
    if (!impl->is_hcr_running) {
        impl->scheduler.Record([hcr_setup = impl->hcr_setup](vk::CommandBuffer cmdbuf) {
            cmdbuf.BeginConditionalRenderingEXT(hcr_setup);
        });
    }
    impl->is_hcr_running = true;
}

void QueryCacheRuntime::HostConditionalRenderingCompareValueImpl(VideoCommon::LookupData object,
                                                                 bool is_equal) {
    {
        std::scoped_lock lk(impl->buffer_cache.mutex);
        static constexpr auto sync_info = VideoCommon::ObtainBufferSynchronize::FullSynchronize;
        const auto post_op = VideoCommon::ObtainBufferOperation::DoNothing;
        const auto [buffer, offset] =
            impl->buffer_cache.ObtainCPUBuffer(object.address, 8, sync_info, post_op);
        impl->hcr_buffer = buffer->Handle();
        impl->hcr_offset = offset;
    }
    if (impl->hcr_is_set) {
        if (impl->hcr_setup.buffer == impl->hcr_buffer &&
            impl->hcr_setup.offset == impl->hcr_offset) {
            return;
        }
    }
    bool was_running = impl->is_hcr_running;
    if (was_running) {
        PauseHostConditionalRendering();
    }
    impl->hcr_setup.buffer = impl->hcr_buffer;
    impl->hcr_setup.offset = impl->hcr_offset;
    impl->hcr_setup.flags = is_equal ? VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT : 0;
    impl->hcr_is_set = true;
    if (impl->hcr_active_hook) {
        *impl->hcr_active_hook = true;
    }
    impl->is_hcr_running = false;
    if (was_running) {
        ResumeHostConditionalRendering();
    }
}

void QueryCacheRuntime::HostConditionalRenderingCompareBCImpl(DAddr address, bool is_equal,
                                                              bool compare_to_zero) {
    VkBuffer to_resolve;
    u32 to_resolve_offset;
    const u32 resolve_size = compare_to_zero ? 8 : 24;
    {
        std::scoped_lock lk(impl->buffer_cache.mutex);
        const auto sync_info = VideoCommon::ObtainBufferSynchronize::FullSynchronize;
        const auto post_op = VideoCommon::ObtainBufferOperation::DoNothing;
        const auto [buffer, offset] =
            impl->buffer_cache.ObtainCPUBuffer(address, resolve_size, sync_info, post_op);
        to_resolve = buffer->Handle();
        to_resolve_offset = static_cast<u32>(offset);
    }
    bool was_running = impl->is_hcr_running;
    if (was_running) {
        PauseHostConditionalRendering();
    }
    impl->conditional_resolve_pass->Resolve(*impl->hcr_resolve_buffer, to_resolve,
                                            to_resolve_offset, compare_to_zero);
    impl->hcr_setup.buffer = *impl->hcr_resolve_buffer;
    impl->hcr_setup.offset = 0;
    impl->hcr_setup.flags = is_equal ? 0 : VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT;
    impl->hcr_is_set = true;
    if (impl->hcr_active_hook) {
        *impl->hcr_active_hook = true;
    }
    impl->is_hcr_running = false;
    if (was_running) {
        ResumeHostConditionalRendering();
    }
}

void QueryCacheRuntime::TraceConditionalRendering(const char* path, bool handled, DAddr address,
                                                 DAddr address_2) {
    if (const u64 trace =
            VideoCommon::QueryTrace::Sample(VideoCommon::QueryTrace::Event::VulkanCondition)) {
        const auto* engine = impl->maxwell3d;
        LOG_INFO(Render_Vulkan,
                 "DKB_CONDITION vulkan n={} gpu={:#x} mode={} device={:#x}/{:#x} path={} "
                 "handled={} hcr_set={} decision={} predicate=unknown inverted={}",
                 trace, engine ? engine->regs.render_enable.Address() : 0,
                 engine ? static_cast<u32>(engine->regs.render_enable.mode) : 0, address, address_2,
                 path, handled, impl->hcr_is_set,
                 !handled ? "cpu-fallback" : impl->hcr_is_set ? "GPU-deferred" : "execute-bypass",
                 impl->hcr_is_set &&
                     (impl->hcr_setup.flags & VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT) != 0);
    }
}

bool QueryCacheRuntime::HostConditionalRenderingCompareValue(VideoCommon::LookupData object_1,
                                                             [[maybe_unused]] bool qc_dirty) {
    impl->hcr_ever_used = true;
    if (!impl->device.IsExtConditionalRendering()) {
        TraceConditionalRendering("extension-unavailable", false, object_1.address);
        return false;
    }
    HostConditionalRenderingCompareBCImpl(object_1.address, true, true);
    TraceConditionalRendering("resolve-zero", true, object_1.address);
    return true;
}

bool QueryCacheRuntime::HostConditionalRenderingCompareValues(VideoCommon::LookupData object_1,
                                                              VideoCommon::LookupData object_2,
                                                              bool qc_dirty, bool equal_check) {
    impl->hcr_ever_used = true;
    if (!impl->device.IsExtConditionalRendering()) {
        TraceConditionalRendering("extension-unavailable", false, object_1.address, object_2.address);
        return false;
    }

    const auto check_in_bc = [&](DAddr address) {
        return impl->buffer_cache.IsRegionGpuModified(address, 8);
    };
    const auto check_value = [&](DAddr address) {
        u8* ptr = impl->device_memory.GetPointer<u8>(address);
        u64 value{};
        if (ptr != nullptr) {
            std::memcpy(&value, ptr, sizeof(value));
        }
        return value == 0;
    };
    std::array<VideoCommon::LookupData*, 2> objects{&object_1, &object_2};
    std::array<bool, 2> is_in_bc{};
    std::array<bool, 2> is_in_qc{};
    std::array<bool, 2> is_in_ac{};
    std::array<bool, 2> is_null{};
    {
        std::scoped_lock lk(impl->buffer_cache.mutex);
        for (size_t i = 0; i < 2; i++) {
            is_in_qc[i] = objects[i]->found_query != nullptr;
            is_in_bc[i] = !is_in_qc[i] && check_in_bc(objects[i]->address);
            is_in_ac[i] = is_in_qc[i] || is_in_bc[i];
        }
    }

    if (!is_in_ac[0] && !is_in_ac[1]) {
        EndHostConditionalRendering();
        TraceConditionalRendering("uncached", false, object_1.address, object_2.address);
        return false;
    }

    if (!qc_dirty && !is_in_bc[0] && !is_in_bc[1]) {
        EndHostConditionalRendering();
        TraceConditionalRendering("guest-synchronized", false, object_1.address, object_2.address);
        return false;
    }

    auto driver_id = impl->device.GetDriverID();
    const bool is_gpu_high = Settings::IsGPULevelHigh();

    if ((!is_gpu_high && driver_id == VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS) || IsTilerQueryDriver(driver_id)) {
        EndHostConditionalRendering();
        TraceConditionalRendering("driver-bypass", true, object_1.address, object_2.address);
        return true;
    }

    for (size_t i = 0; i < 2; i++) {
        is_null[i] = !is_in_ac[i] && check_value(objects[i]->address);
    }

    for (size_t i = 0; i < 2; i++) {
        if (is_null[i]) {
            size_t j = (i + 1) % 2;
            HostConditionalRenderingCompareValueImpl(*objects[j], equal_check);
            TraceConditionalRendering(i == 0 ? "initial-zero" : "current-zero", true,
                                      object_1.address, object_2.address);
            return true;
        }
    }

    if (!is_gpu_high) {
        EndHostConditionalRendering();
        TraceConditionalRendering("accuracy-bypass", true, object_1.address, object_2.address);
        return true;
    }

    if (!is_in_bc[0] && !is_in_bc[1]) {
        EndHostConditionalRendering();
        TraceConditionalRendering("query-cache-bypass", true, object_1.address, object_2.address);
        return true;
    }
    HostConditionalRenderingCompareBCImpl(object_1.address, equal_check);
    TraceConditionalRendering("resolve-compare", true, object_1.address, object_2.address);
    return true;
}

QueryCacheRuntime::~QueryCacheRuntime() = default;

VideoCommon::StreamerInterface* QueryCacheRuntime::GetStreamerInterface(QueryType query_type) {
    switch (query_type) {
    case QueryType::Payload:
        return &impl->guest_streamer;
    case QueryType::ZPassPixelCount64:
        return &impl->sample_streamer;
    case QueryType::StreamingByteCount:
        return &impl->tfb_streamer;
    case QueryType::StreamingPrimitivesNeeded:
    case QueryType::VtgPrimitivesOut:
    case QueryType::StreamingPrimitivesSucceeded:
        return &impl->primitives_succeeded_streamer;
    case QueryType::StreamingPrimitivesNeededMinusSucceeded:
        return &impl->primitives_needed_minus_succeeded_streamer;
    default:
        return nullptr;
    }
}

void QueryCacheRuntime::BeginCoalescedWfi(VkPipelineStageFlags wfi_flags) noexcept {
    impl->pending_wfi_flags = wfi_flags;
    impl->coalesced_wfi_recorded = false;
}

bool QueryCacheRuntime::EndCoalescedWfi() noexcept {
    impl->pending_wfi_flags = 0;
    return std::exchange(impl->coalesced_wfi_recorded, false);
}

void QueryCacheRuntime::Barriers(bool is_prebarrier) {
    static constexpr VkMemoryBarrier READ_BARRIER{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
    };
    static constexpr VkMemoryBarrier WRITE_BARRIER{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
    };
    impl->scheduler.RequestOutsideRenderPassOperationContext();
    if (is_prebarrier) {
        static const bool opt_wfi_dedup = [] {
            const char* value = std::getenv("EDEN_NX2_OPT_WFI_DEDUP");
            return value == nullptr || value[0] != '0';
        }();
        // When no PresyncWrites() ran (e.g. GuestStreamer payload sync only) and a full WFI
        // barrier just ran (such as EndRenderPass+WFI right above), all prior GPU writes are
        // already visible to ALL_COMMANDS (including TRANSFER_READ|WRITE).
        if (opt_wfi_dedup && !impl->scheduler.GpuWorkSinceWfi()) {
            impl->wfi_clean_before_sync = true;
            return;
        }
        impl->wfi_clean_before_sync = false;
        impl->scheduler.Record([](vk::CommandBuffer cmdbuf) {
            cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT, 0, READ_BARRIER);
        });
    } else if (impl->pending_wfi_flags != 0) {
        impl->wfi_clean_before_sync = false;
        const VkPipelineStageFlags src_stages =
            std::exchange(impl->pending_wfi_flags, 0) | VK_PIPELINE_STAGE_TRANSFER_BIT;
        impl->scheduler.Record([src_stages](vk::CommandBuffer cmdbuf) {
            static constexpr VkMemoryBarrier COALESCED_WFI_BARRIER{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            };
            cmdbuf.PipelineBarrier(src_stages,
                                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                                   0, COALESCED_WFI_BARRIER);
        });
        impl->scheduler.NoteWfiRecorded();
        impl->coalesced_wfi_recorded = true;
    } else if (std::exchange(impl->wfi_clean_before_sync, false)) {
        // Prior GPU work was already synchronized by WFI before SyncWrites(), and SyncWrites()
        // only recorded TRANSFER copies; synchronizing TRANSFER -> ALL_COMMANDS|HOST preserves
        // the clean WFI state so an immediately following WaitForIdle() can skip a second WFI.
        impl->scheduler.Record([](vk::CommandBuffer cmdbuf) {
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                                   0, WRITE_BARRIER);
        });
        impl->scheduler.NoteWfiRecorded();
    } else {
        impl->scheduler.Record([](vk::CommandBuffer cmdbuf) {
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER_HOST, 0, WRITE_BARRIER);
        });
    }
}

bool QueryCacheRuntime::HasRegisteredGuestSync(
    std::span<const VideoCommon::SyncValuesStruct> values) const {
    if (values.empty()) {
        return false;
    }
    std::scoped_lock lk(impl->buffer_cache.mutex);
    for (const auto& sync_val : values) {
        if (impl->buffer_cache.IsRegionRegistered(sync_val.address, sync_val.size)) {
            return true;
        }
    }
    return false;
}

bool QueryCacheRuntime::HasRegisteredSamplesSync(std::span<const DAddr> addresses) const {
    if (impl->hcr_ever_used) {
        return true;
    }
    if (addresses.empty()) {
        return false;
    }
    std::scoped_lock lk(impl->buffer_cache.mutex);
    for (const DAddr addr : addresses) {
        if (impl->buffer_cache.IsRegionRegistered(addr, SamplesQueryBank::QUERY_SIZE)) {
            return true;
        }
    }
    return false;
}

u64 QueryCacheRuntime::TryPruneUnregisteredSyncs(
    bool check_guest, std::span<const VideoCommon::SyncValuesStruct> guest_values,
    bool check_samples) {
    constexpr u64 payload_bit = 1ULL << static_cast<u64>(QueryType::Payload);
    constexpr u64 samples_bit = 1ULL << static_cast<u64>(QueryType::ZPassPixelCount64);
    u64 pruned = 0;

    const bool can_prune_samples =
        check_samples && !impl->hcr_ever_used && impl->sample_streamer.CanPrunePendingSync();
    const std::span<const DAddr> sample_addrs =
        can_prune_samples ? impl->sample_streamer.CollectPendingSyncAddrs()
                          : std::span<const DAddr>{};

    const bool need_guest_check = check_guest && !guest_values.empty();
    const bool need_samples_check = can_prune_samples && !sample_addrs.empty();

    bool guest_registered = false;
    bool samples_registered = !can_prune_samples;
    if (need_guest_check || need_samples_check) {
        std::scoped_lock lk(impl->buffer_cache.mutex);
        if (need_guest_check) {
            for (const auto& sync_val : guest_values) {
                if (impl->buffer_cache.IsRegionRegistered(sync_val.address, sync_val.size)) {
                    guest_registered = true;
                    break;
                }
            }
        }
        if (need_samples_check) {
            for (const DAddr addr : sample_addrs) {
                if (impl->buffer_cache.IsRegionRegistered(addr, SamplesQueryBank::QUERY_SIZE)) {
                    samples_registered = true;
                    break;
                }
            }
        }
    }

    if (check_guest && !guest_registered) {
        pruned |= payload_bit;
    }
    if (can_prune_samples) {
        if (!samples_registered) {
            impl->sample_streamer.ClearPrunedPendingSync();
            pruned |= samples_bit;
        } else {
            impl->sample_streamer.ClearSyncAddrsScratch();
        }
    }
    return pruned;
}

template <typename SyncValuesType>
void QueryCacheRuntime::SyncValues(std::span<SyncValuesType> values, VkBuffer base_src_buffer,
                                   bool force_host_sync) {
    if (values.size() == 0) {
        return;
    }
    const bool playing_unlent_sync =
        VideoCommon::GpuSplit::PlayingUnlent() && VideoCommon::GpuSplit::QuerySyncEnabled();
    std::unique_lock lk(impl->buffer_cache.mutex, std::defer_lock);
    if (!playing_unlent_sync) {
        lk.lock();
        if constexpr (SyncValuesType::GeneratesBaseBuffer) {
            impl->filtered_sync_values.clear();
            for (const auto& sync_val : values) {
                if (impl->buffer_cache.IsRegionRegistered(sync_val.address, sync_val.size)) {
                    impl->filtered_sync_values.push_back(sync_val);
                }
            }
            if (impl->filtered_sync_values.empty()) {
                return;
            }
            values = std::span<SyncValuesType>{impl->filtered_sync_values};
        } else if (!force_host_sync && !impl->hcr_ever_used) {
            impl->filtered_host_sync_values.clear();
            for (const auto& sync_val : values) {
                if (impl->buffer_cache.IsRegionRegistered(sync_val.address, sync_val.size)) {
                    impl->filtered_host_sync_values.push_back(sync_val);
                }
            }
            if (impl->filtered_host_sync_values.empty()) {
                return;
            }
            values = std::span<SyncValuesType>{impl->filtered_host_sync_values};
        }
    }
    impl->redirect_cache.clear();
    impl->little_cache.clear();
    size_t total_size = 0;
    for (auto& sync_val : values) {
        total_size += sync_val.size;
        bool found = false;
        DAddr base = Common::AlignDown(sync_val.address, Core::DEVICE_PAGESIZE);
        DAddr base_end = base + Core::DEVICE_PAGESIZE;
        for (size_t i = 0; i < impl->little_cache.size(); i++) {
            const auto set_found = [&] {
                impl->redirect_cache.push_back(i);
                found = true;
            };
            auto& loc = impl->little_cache[i];
            if (base < loc.second && loc.first < base_end) {
                set_found();
                break;
            }
            if (loc.first == base_end) {
                loc.first = base;
                set_found();
                break;
            }
            if (loc.second == base) {
                loc.second = base_end;
                set_found();
                break;
            }
        }
        if (!found) {
            impl->redirect_cache.push_back(impl->little_cache.size());
            impl->little_cache.emplace_back(base, base_end);
        }
    }

    // Vulkan part.
    if (playing_unlent_sync) {
        // EDEN_NX2_RENDER_QUERY_SYNC_E: outside a lent call, into the buffers the back obtained
        // for this op (and outdated the read downloads of); the back's cache is not entered.
        impl->buffers_to_upload_to.clear();
        for (const auto& [begin, end] : impl->little_cache) {
            const QuerySyncTarget* target = nullptr;
            if (t_query_sync_targets != nullptr) {
                for (const QuerySyncTarget& candidate : *t_query_sync_targets) {
                    if (candidate.begin <= begin && end <= candidate.begin + candidate.bytes) {
                        target = &candidate;
                        break;
                    }
                }
            }
            if (target == nullptr) [[unlikely]] {
                VideoCommon::GpuSplit::Get().NoteQuerySyncMissing();
                return;
            }
            impl->buffers_to_upload_to.emplace_back(target->buffer,
                                                    target->offset + (begin - target->begin));
        }
    } else {
        impl->buffer_cache.BufferOperations([&] {
            impl->buffers_to_upload_to.clear();
            for (auto& pair : impl->little_cache) {
                static constexpr auto sync_info =
                    VideoCommon::ObtainBufferSynchronize::FullSynchronize;
                const auto post_op = VideoCommon::ObtainBufferOperation::DoNothing;
                const auto [buffer, offset] = impl->buffer_cache.ObtainCPUBuffer(
                    pair.first, static_cast<u32>(pair.second - pair.first), sync_info, post_op);
                impl->buffers_to_upload_to.emplace_back(buffer->Handle(), offset);
            }
        });
        // The copies below are GPU writes the buffer cache doesn't record: reads taken before
        // them must not keep the bytes they downloaded as the newest.
        for (const auto& value : values) {
            impl->buffer_cache.OutdateReadDownloads(value.address, value.size);
        }
        lk.unlock();
    }

    VkBuffer src_buffer;
    [[maybe_unused]] StagingBufferRef ref;
    const size_t num_buffers = impl->little_cache.size();
    if (impl->copies_setup.size() < num_buffers) {
        impl->copies_setup.resize(num_buffers);
    }
    for (size_t i = 0; i < num_buffers; ++i) {
        impl->copies_setup[i].clear();
    }
    if constexpr (SyncValuesType::GeneratesBaseBuffer) {
        ref = impl->staging_pool.Request(total_size, MemoryUsage::Upload);
        size_t current_offset = ref.offset;
        size_t accumulated_size = 0;
        for (size_t i = 0; i < values.size(); i++) {
            size_t which_copy = impl->redirect_cache[i];
            impl->copies_setup[which_copy].emplace_back(VkBufferCopy{
                .srcOffset = current_offset + accumulated_size,
                .dstOffset = impl->buffers_to_upload_to[which_copy].second + values[i].address -
                             impl->little_cache[which_copy].first,
                .size = values[i].size,
            });
            std::memcpy(ref.mapped_span.data() + accumulated_size, &values[i].value,
                        values[i].size);
            accumulated_size += values[i].size;
        }
        src_buffer = ref.buffer;
    } else {
        for (size_t i = 0; i < values.size(); i++) {
            size_t which_copy = impl->redirect_cache[i];
            impl->copies_setup[which_copy].emplace_back(VkBufferCopy{
                .srcOffset = values[i].offset,
                .dstOffset = impl->buffers_to_upload_to[which_copy].second + values[i].address -
                             impl->little_cache[which_copy].first,
                .size = values[i].size,
            });
        }
        src_buffer = base_src_buffer;
    }

    impl->scheduler.RequestOutsideRenderPassOperationContext();
    Scheduler::CountCopy(impl->buffers_to_upload_to.size());
    if (impl->buffers_to_upload_to.size() == 1 && impl->copies_setup[0].size() <= 4) [[likely]] {
        struct SingleSyncCopy {
            VkBuffer src;
            VkBuffer dst;
            u32 count;
            std::array<VkBufferCopy, 4> copies;
        };
        static_assert(std::is_trivially_destructible_v<SingleSyncCopy>);
        SingleSyncCopy sync{};
        sync.src = src_buffer;
        sync.dst = impl->buffers_to_upload_to[0].first;
        sync.count = static_cast<u32>(impl->copies_setup[0].size());
        std::memcpy(sync.copies.data(), impl->copies_setup[0].data(),
                    sync.count * sizeof(VkBufferCopy));
        impl->scheduler.Record([sync](vk::CommandBuffer cmdbuf) {
            cmdbuf.CopyBuffer(sync.src, sync.dst,
                              vk::Span<VkBufferCopy>(sync.copies.data(), sync.count));
        });
        impl->buffers_to_upload_to.clear();
        impl->copies_setup[0].clear();
        return;
    }
    impl->copies_setup.resize(num_buffers);
    impl->scheduler.Record([src_buffer, dst_buffers = std::move(impl->buffers_to_upload_to), vk_copies = std::move(impl->copies_setup)](vk::CommandBuffer cmdbuf) {
        size_t size = dst_buffers.size();
        for (size_t i = 0; i < size; i++) {
            cmdbuf.CopyBuffer(src_buffer, dst_buffers[i].first, vk_copies[i]);
        }
    });
}

} // namespace Vulkan

namespace VideoCommon {

template class QueryCacheBase<Vulkan::QueryCacheParams>;

} // namespace VideoCommon
