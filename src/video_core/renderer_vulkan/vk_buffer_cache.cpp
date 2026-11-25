// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <cstring>
#include <cstdlib>
#include <optional>
#include <span>
#include <vector>

#include "common/scope_exit.h"
#include "video_core/buffer_cache/buffer_cache_base.h"
#include "video_core/gpu_split.h"
#include "video_core/nx2_perf.h"
#include "video_core/nx2_profile.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_query_cache.h"
#include "video_core/renderer_vulkan/vertex_repack.h"

#include "video_core/renderer_vulkan/maxwell_to_vk.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "video_core/texture_cache/util.h"

namespace Vulkan {
namespace {
// Zero-filled space after each buffer on MoltenVK. Shaders declare every constant buffer at its
// full 64 KiB and Metal validates that length from the binding offset.
constexpr VkDeviceSize MOLTENVK_BUFFER_TAIL = 65536;

void HostReadBarrier(vk::CommandBuffer cmdbuf) {
    const VkMemoryBarrier barrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                           barrier);
}

VkBufferCopy MakeBufferCopy(const VideoCommon::BufferCopy& copy) {
    return VkBufferCopy{
        .srcOffset = copy.src_offset,
        .dstOffset = copy.dst_offset,
        .size = copy.size,
    };
}

VkIndexType IndexTypeFromNumElements(const Device& device, u32 num_elements) {
    if (num_elements <= 0xff && device.IsExtIndexTypeUint8Supported()) {
        return VK_INDEX_TYPE_UINT8_EXT;
    }
    if (num_elements <= 0xffff) {
        return VK_INDEX_TYPE_UINT16;
    }
    return VK_INDEX_TYPE_UINT32;
}

size_t BytesPerIndex(VkIndexType index_type) {
    switch (index_type) {
    case VK_INDEX_TYPE_UINT8_EXT:
        return 1;
    case VK_INDEX_TYPE_UINT16:
        return 2;
    case VK_INDEX_TYPE_UINT32:
        return 4;
    default:
        ASSERT_MSG(false, "Invalid index type={}", index_type);
        return 1;
    }
}

vk::Buffer CreateBuffer(const Device& device, const MemoryAllocator& memory_allocator,
                        StagingBufferPool& staging_pool, u64 size, VkDeviceSize sparse_alignment) {
    VkBufferUsageFlags flags =
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
        VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
        VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    if (device.IsExtTransformFeedbackSupported()) {
        flags |= VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT;
    }
    if (device.IsExtConditionalRendering()) {
        flags |= VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT;
    }
    if (device.IsBufferDeviceAddressSupported()) {
        flags |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }
    const VkBufferCreateInfo buffer_ci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = size + (device.IsMoltenVK() ? MOLTENVK_BUFFER_TAIL : 0),
        .usage = flags,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    // The staging pool holds most of the memory that can be freed now (#262: 926 MiB of an Intel
    // UHD's 3.2 GB heap when a 128 KiB buffer had no room after a scene change).
    return CreateAfterRecovery(
        [&] {
            if (sparse_alignment > 1) {
                return memory_allocator.CreateBuffer(buffer_ci, MemoryUsage::DeviceLocal,
                                                     sparse_alignment);
            }
            return memory_allocator.CreateBuffer(
                buffer_ci, device.IsMoltenVK() ? MemoryUsage::Stream : MemoryUsage::DeviceLocal);
        },
        [&] {
            static u32 logged{};
            if (logged++ < 32) {
                LOG_WARNING(Render_Vulkan,
                            "No memory for a {} byte buffer; freeing staging buffers and retrying",
                            size);
            }
            staging_pool.ReleaseMemory();
        });
}

template <size_t N>
[[nodiscard]] std::optional<std::pair<u64, u64>> InsertMergedRange(
    std::array<std::pair<u64, u64>, N>& ranges, u32& count, u64 begin, u64 end) noexcept {
    // Binary search for the first entry with ranges[lo].second >= begin.
    u32 lo = 0;
    u32 search_hi = count;
    while (lo < search_hi) {
        const u32 mid = lo + ((search_hi - lo) >> 1);
        if (ranges[mid].second < begin) {
            lo = mid + 1;
        } else {
            search_hi = mid;
        }
    }

    if (lo < count && ranges[lo].first <= begin && end <= ranges[lo].second) {
        return ranges[lo];
    }

    u32 hi = lo;
    while (hi < count && ranges[hi].first <= end) {
        ++hi;
    }

    if (lo < hi) {
        const u64 merged_begin = (std::min)(begin, ranges[lo].first);
        const u64 merged_end = (std::max)(end, ranges[hi - 1].second);
        ranges[lo] = {merged_begin, merged_end};
        const u32 removed = hi - lo - 1;
        if (removed != 0) {
            for (u32 i = hi; i < count; ++i) {
                ranges[i - removed] = ranges[i];
            }
            count -= removed;
        }
        return ranges[lo];
    }

    if (count == N) {
        return std::nullopt;
    }

    for (u32 i = count; i > lo; --i) {
        ranges[i] = ranges[i - 1];
    }
    ranges[lo] = {begin, end};
    ++count;
    return ranges[lo];
}

template <size_t N>
[[nodiscard]] bool OverlapsSortedRanges(const std::array<std::pair<u64, u64>, N>& ranges, u32 count,
                                        u64 begin, u64 end) noexcept {
    u32 lo = 0;
    u32 hi = count;
    while (lo < hi) {
        const u32 mid = lo + ((hi - lo) >> 1);
        if (ranges[mid].second <= begin) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo < count && ranges[lo].first < end;
}

template <size_t N>
void PruneCoveredRanges(std::array<std::pair<u64, u64>, N>& ranges, u32& count, u64 cover_begin,
                        u64 cover_end) noexcept {
    u32 dst = 0;
    for (u32 src = 0; src < count; ++src) {
        if (cover_begin <= ranges[src].first && ranges[src].second <= cover_end) {
            continue;
        }
        if (dst != src) {
            ranges[dst] = ranges[src];
        }
        ++dst;
    }
    count = dst;
}
} // Anonymous namespace

Buffer::Buffer(BufferCacheRuntime& runtime, VideoCommon::NullBufferParams null_params)
    : VideoCommon::BufferBase(null_params), master_semaphore{&runtime.master_semaphore},
      per_tick_usage{runtime.per_tick_usage}, scheduler{&runtime.scheduler}, tracker{4096} {
    if (runtime.device.HasNullDescriptor()) {
        return;
    }
    device = &runtime.device;
    buffer = runtime.CreateNullBuffer();
    raw_handle = *buffer;
    is_null = true;
    if (device->IsBufferDeviceAddressSupported()) {
        device_address = device->GetLogical().GetBufferDeviceAddress(*buffer);
    }
}

Buffer::Buffer(BufferCacheRuntime& runtime, DAddr cpu_addr_, u64 size_bytes_,
               bool sparse_compatible_)
    : VideoCommon::BufferBase(cpu_addr_, size_bytes_),
      master_semaphore{&runtime.master_semaphore}, per_tick_usage{runtime.per_tick_usage},
      sparse_compatible{sparse_compatible_}, device{&runtime.device},
      scheduler{&runtime.scheduler},
      buffer{CreateBuffer(*device, runtime.memory_allocator, runtime.staging_pool, SizeBytes(),
                          runtime.SparseAlignmentFor(sparse_compatible_))},
      tracker{SizeBytes()} {
    raw_handle = *buffer;
    if (device->IsMoltenVK()) {
        runtime.scheduler.RequestOutsideRenderPassOperationContext();
        runtime.scheduler.Record([handle = *buffer, offset = SizeBytes()](vk::CommandBuffer cmdbuf) {
            cmdbuf.FillBuffer(handle, offset, MOLTENVK_BUFFER_TAIL, 0);
            const VkMemoryBarrier barrier{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_UNIFORM_READ_BIT,
            };
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   0, barrier);
        });
    }
    if (runtime.device.NamesObjects()) {
        buffer.SetObjectNameEXT(fmt::format("Buffer {:#x}", CpuAddr()).c_str());
    }
    if (device->IsBufferDeviceAddressSupported()) {
        device_address = device->GetLogical().GetBufferDeviceAddress(*buffer);
    }
}

bool Buffer::IsRegionUsedCurrentTick(u64 offset, u64 size) const noexcept {
    const u64 end = size > (~u64{0} - offset) ? ~u64{0} : offset + size;
    if (end <= offset) {
        return false;
    }
    if (OverlapsSortedRanges(large_ranges, num_large_ranges, offset, end)) {
        return true;
    }
    if (OverlapsSortedRanges(small_ranges, num_small_ranges, offset, end)) {
        return true;
    }
    return tracker_dirty && tracker.IsUsed(offset, size);
}

void Buffer::MarkUsageSlow(u64 offset, u64 size, u64 current_tick) noexcept {
    last_usage_tick = current_tick;
    if (!per_tick_usage) {
        tracker.Track(offset, size);
        return;
    }
    if (usage_tick != current_tick) {
        usage_tick = current_tick;
        num_large_ranges = 0;
        num_small_ranges = 0;
        last_mark_begin = 0;
        last_mark_end = 0;
        if (tracker_dirty) {
            tracker.Reset();
            tracker_dirty = false;
        }
    }
    if (size == 0) {
        return;
    }
    const u64 end = size > (~u64{0} - offset) ? ~u64{0} : offset + size;
    if (end <= offset) {
        return;
    }

    // Fast path: already covered by an existing large range (e.g., 984 MiB heap SSBO).
    for (u32 i = 0; i < num_large_ranges; ++i) {
        if (large_ranges[i].first <= offset && end <= large_ranges[i].second) {
            last_mark_begin = large_ranges[i].first;
            last_mark_end = large_ranges[i].second;
            return;
        }
    }

    // Large ranges (>= 256 KiB) stay in the inline array in O(1), never touching
    // UsageTracker::pages (eliminating multi-megabyte fills and resets on 1 GiB ring buffers).
    if (end - offset >= LARGE_RANGE_THRESHOLD) {
        if (const auto merged = InsertMergedRange(large_ranges, num_large_ranges, offset, end)) {
            last_mark_begin = merged->first;
            last_mark_end = merged->second;
            PruneCoveredRanges(small_ranges, num_small_ranges, merged->first, merged->second);
            return;
        }
        tracker.Track(offset, size);
        tracker_dirty = true;
        if (end <= SizeBytes()) {
            last_mark_begin = offset;
            last_mark_end = end;
        }
        return;
    }

    // Track up to 64 disjoint small ranges inline so tracker_dirty stays false and
    // UsageTracker::Reset() avoids clearing wide page spans on large buffers.
    if (const auto merged = InsertMergedRange(small_ranges, num_small_ranges, offset, end)) {
        last_mark_begin = merged->first;
        last_mark_end = merged->second;
        return;
    }

    // Overflow fallback (> 64 disjoint small intervals in one tick): exact 64 B bitmap.
    tracker.Track(offset, size);
    tracker_dirty = true;
    if (end <= SizeBytes()) {
        last_mark_begin = offset;
        last_mark_end = end;
    }
}

VkBufferView Buffer::View(u32 offset, u32 size, VideoCore::Surface::PixelFormat format) {
    if (!device) {
        // Null buffer supported, return a null descriptor
        return VK_NULL_HANDLE;
    } else if (is_null) {
        // Null buffer not supported, adjust offset and size
        offset = 0;
        size = 0;
    }
    const auto it{std::ranges::find_if(views, [offset, size, format](const BufferView& view) {
        return offset == view.offset && size == view.size && format == view.format;
    })};
    if (it != views.end()) {
        return *it->handle;
    }
    views.push_back({
        .offset = offset,
        .size = size,
        .format = format,
        .handle = device->GetLogical().CreateBufferView({
            .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .buffer = *buffer,
            .format = MaxwellToVK::SurfaceFormat(*device, FormatType::Buffer, false, format).format,
            .offset = offset,
            .range = size,
        }),
    });
    return *views.back().handle;
}

class QuadIndexBuffer {
public:
    QuadIndexBuffer(const Device& device_, MemoryAllocator& memory_allocator_,
                    Scheduler& scheduler_, StagingBufferPool& staging_pool_)
        : device{device_}, memory_allocator{memory_allocator_}, scheduler{scheduler_},
          staging_pool{staging_pool_} {}

    virtual ~QuadIndexBuffer() = default;

    void UpdateBuffer(u32 num_indices_) {
        while (!retired_buffers.empty() && scheduler.IsFree(retired_buffers.front().first)) {
            retired_buffers.erase(retired_buffers.begin());
        }
        if (num_indices_ <= num_indices) {
            return;
        }

        // Commands recorded so far may still use the old buffer: it stays until the GPU is past
        // them. Waiting for the GPU here stalled the thread ~150 ms in the middle of a load.
        if (buffer) {
            retired_buffers.emplace_back(scheduler.CurrentTick(), std::move(buffer));
        }

        // Grown by at least half, so that a draw count creeping up doesn't redo this every time.
        num_indices = (std::max)(num_indices_, num_indices + num_indices / 2);
        index_type = IndexTypeFromNumElements(device, num_indices);

        const u32 num_quads = GetQuadsNum(num_indices);
        const u32 num_triangle_indices = num_quads * 6;
        const u32 num_first_offset_copies = 4;
        const size_t bytes_per_index = BytesPerIndex(index_type);
        const size_t size_bytes = num_triangle_indices * bytes_per_index * num_first_offset_copies;
        const VkBufferCreateInfo buffer_ci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .size = size_bytes,
            .usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
        };
        buffer = memory_allocator.CreateBuffer(buffer_ci, MemoryUsage::DeviceLocal);
        if (device.NamesObjects()) {
            buffer.SetObjectNameEXT("Quad LUT");
        }

        const bool host_visible = buffer.IsHostVisible();
        const StagingBufferRef staging = [&] {
            if (host_visible) {
                return StagingBufferRef{};
            }
            return staging_pool.Request(size_bytes, MemoryUsage::Upload);
        }();

        u8* staging_data = host_visible ? buffer.Mapped().data() : staging.mapped_span.data();
        const size_t quad_size = bytes_per_index * 6;

        for (u32 first = 0; first < num_first_offset_copies; ++first) {
            for (u32 quad = 0; quad < num_quads; ++quad) {
                MakeAndUpdateIndices(staging_data, quad_size, quad, first);
                staging_data += quad_size;
            }
        }

        if (!host_visible) {
            scheduler.RequestOutsideRenderPassOperationContext();
            scheduler.Record([src_buffer = staging.buffer, src_offset = staging.offset,
                              dst_buffer = *buffer, size_bytes](vk::CommandBuffer cmdbuf) {
                const VkBufferCopy copy{
                    .srcOffset = src_offset,
                    .dstOffset = 0,
                    .size = size_bytes,
                };
                const VkBufferMemoryBarrier write_barrier{
                    .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_INDEX_READ_BIT,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .buffer = dst_buffer,
                    .offset = 0,
                    .size = size_bytes,
                };
                cmdbuf.CopyBuffer(src_buffer, dst_buffer, copy);
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, write_barrier);
            });
        } else {
            buffer.Flush();
        }
    }

    void BindBuffer(u32 first) {
        const VkIndexType index_type_ = index_type;
        const size_t sub_first_offset = static_cast<size_t>(first % 4) * GetQuadsNum(num_indices);
        const size_t offset =
            (sub_first_offset + GetQuadsNum(first)) * 6ULL * BytesPerIndex(index_type);
        scheduler.Record([buffer_ = *buffer, index_type_, offset](vk::CommandBuffer cmdbuf) {
            cmdbuf.BindIndexBuffer(buffer_, offset, index_type_);
        });
    }

protected:
    virtual u32 GetQuadsNum(u32 num_indices) const = 0;

    virtual void MakeAndUpdateIndices(u8* staging_data, size_t quad_size, u32 quad, u32 first) = 0;

    const Device& device;
    MemoryAllocator& memory_allocator;
    Scheduler& scheduler;
    StagingBufferPool& staging_pool;

    vk::Buffer buffer{};
    std::vector<std::pair<u64, vk::Buffer>> retired_buffers; ///< GPU tick that frees each one
    MemoryCommit memory_commit{};
    VkIndexType index_type{};
    u32 num_indices = 0;
};

class QuadArrayIndexBuffer : public QuadIndexBuffer {
public:
    QuadArrayIndexBuffer(const Device& device_, MemoryAllocator& memory_allocator_,
                         Scheduler& scheduler_, StagingBufferPool& staging_pool_)
        : QuadIndexBuffer(device_, memory_allocator_, scheduler_, staging_pool_) {}

    ~QuadArrayIndexBuffer() = default;

private:
    u32 GetQuadsNum(u32 num_indices_) const override {
        return num_indices_ / 4;
    }

    template <typename T>
    static std::array<T, 6> MakeIndices(u32 quad, u32 first) {
        std::array<T, 6> indices{0, 1, 2, 0, 2, 3};
        for (T& index : indices) {
            index = static_cast<T>(first + index + quad * 4);
        }
        return indices;
    }

    void MakeAndUpdateIndices(u8* staging_data, size_t quad_size, u32 quad, u32 first) override {
        switch (index_type) {
        case VK_INDEX_TYPE_UINT8_EXT:
            std::memcpy(staging_data, MakeIndices<u8>(quad, first).data(), quad_size);
            break;
        case VK_INDEX_TYPE_UINT16:
            std::memcpy(staging_data, MakeIndices<u16>(quad, first).data(), quad_size);
            break;
        case VK_INDEX_TYPE_UINT32:
            std::memcpy(staging_data, MakeIndices<u32>(quad, first).data(), quad_size);
            break;
        default:
            ASSERT(false);
            break;
        }
    }
};

class QuadStripIndexBuffer : public QuadIndexBuffer {
public:
    QuadStripIndexBuffer(const Device& device_, MemoryAllocator& memory_allocator_,
                         Scheduler& scheduler_, StagingBufferPool& staging_pool_)
        : QuadIndexBuffer(device_, memory_allocator_, scheduler_, staging_pool_) {}

    ~QuadStripIndexBuffer() = default;

private:
    u32 GetQuadsNum(u32 num_indices_) const override {
        return num_indices_ >= 4 ? (num_indices_ - 2) / 2 : 0;
    }

    template <typename T>
    static std::array<T, 6> MakeIndices(u32 quad, u32 first) {
        std::array<T, 6> indices{0, 3, 1, 0, 2, 3};
        for (T& index : indices) {
            index = static_cast<T>(first + index + quad * 2);
        }
        return indices;
    }

    void MakeAndUpdateIndices(u8* staging_data, size_t quad_size, u32 quad, u32 first) override {
        switch (index_type) {
        case VK_INDEX_TYPE_UINT8_EXT:
            std::memcpy(staging_data, MakeIndices<u8>(quad, first).data(), quad_size);
            break;
        case VK_INDEX_TYPE_UINT16:
            std::memcpy(staging_data, MakeIndices<u16>(quad, first).data(), quad_size);
            break;
        case VK_INDEX_TYPE_UINT32:
            std::memcpy(staging_data, MakeIndices<u32>(quad, first).data(), quad_size);
            break;
        default:
            ASSERT(false);
            break;
        }
    }
};

BufferCacheRuntime::BufferCacheRuntime(const Device& device_, MemoryAllocator& memory_allocator_,
                                       Scheduler& scheduler_, StagingBufferPool& staging_pool_,
                                       GuestDescriptorQueue& guest_descriptor_queue_,
                                       ComputePassDescriptorQueue& compute_pass_descriptor_queue,
                                       DescriptorPool& descriptor_pool)
    : device{device_}, memory_allocator{memory_allocator_}, scheduler{scheduler_},
      master_semaphore{scheduler_.GetMasterSemaphore()}, staging_pool{staging_pool_},
      guest_descriptor_queue{guest_descriptor_queue_},
      uniform_buffer_alignment{static_cast<u32>(device_.GetUniformBufferAlignment())},
      storage_buffer_alignment{static_cast<u32>(device_.GetStorageBufferAlignment())},
      max_storage_buffer_range{device_.GetMaxStorageBufferRange()},
      quad_index_pass(device, scheduler, descriptor_pool, staging_pool,
                      compute_pass_descriptor_queue),
      multi_range_buffers(device_), per_tick_usage{OptPerTickUsage()} {
    LOG_INFO(Render_Vulkan, "Per-tick buffer usage tracking {}",
             per_tick_usage ? "enabled" : "disabled");
    const VkDriverIdKHR driver_id = device.GetDriverID();
    const bool enable_vertex_repack = VertexRepackEnabled();
    LOG_INFO(Render_Vulkan, "69-byte vertex layout repacking {} ({})",
             enable_vertex_repack ? "enabled" : "disabled",
             "portable Vulkan layout fallback");
    static_vertex_repack =
        StaticVertexRepackEnabled(device.GetMinVertexInputBindingStrideAlignment());
    LOG_INFO(Render_Vulkan, "Vertex repacking without dynamic vertex input {}",
             static_vertex_repack ? "enabled" : "disabled");
    if (enable_vertex_repack) {
        vertex_repack_pass = std::make_unique<VertexRepackPass>(
            device, scheduler, descriptor_pool, staging_pool, compute_pass_descriptor_queue);
    }
    limit_dynamic_storage_buffers = driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY ||
                                    driver_id == VK_DRIVER_ID_ARM_PROPRIETARY;
    if (limit_dynamic_storage_buffers) {
        // Guest storage buffers are bound as plain VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, so the
        // per-stage limit applies, not the much lower dynamic one (16 on Adreno 830, which left
        // Ocarina of Time's compute shaders with half their buffers unbound).
        max_dynamic_storage_buffers = device.GetMaxPerStageDescriptorStorageBuffers();
    }
    if (device.SupportsUint8Indices()) {
        uint8_pass = std::make_unique<Uint8Pass>(device, scheduler, descriptor_pool, staging_pool,
                                                 compute_pass_descriptor_queue);
    }
    quad_array_index_buffer = std::make_shared<QuadArrayIndexBuffer>(device_, memory_allocator_,
                                                                     scheduler_, staging_pool_);
    quad_strip_index_buffer = std::make_shared<QuadStripIndexBuffer>(device_, memory_allocator_,
                                                                     scheduler_, staging_pool_);
}

u32 BufferCacheRuntime::SetVertexRepackLayout(const Tegra::Engines::Maxwell3D::Regs& regs,
                                            bool dynamic_input) {
    const u32 old_mask = vertex_repack_mask;
    const bool input_supported = VertexRepackInputSupported(dynamic_input, static_vertex_repack);
    vertex_repack_mask =
        vertex_repack_pass && input_supported ? ::Vulkan::VertexRepackMask(regs) : 0;
    if (vertex_repack_mask != old_mask) {
        if (cache_filter_epoch != nullptr && (vertex_repack_mask & ~old_mask) != 0) {
            cache_filter_epoch->fetch_add(1, std::memory_order_release);
        }
        LOG_DEBUG(Render_Vulkan, "Vertex repack selection: mask={:#x}, dynamic_input={}",
                  vertex_repack_mask, dynamic_input);
    }
    return old_mask ^ vertex_repack_mask;
}

void BufferCacheRuntime::BindBufferSlow(const Buffer& buffer, u32 offset, u32 size) {
    const VkBuffer handle = buffer.Handle();
    if (handle == VK_NULL_HANDLE) {
        guest_descriptor_queue.AddBuffer(handle, 0, 0, VK_WHOLE_SIZE);
    } else {
        // A descriptor range of 0 is invalid; an unmapped binding covers the null buffer.
        const VkDeviceSize range = buffer.IsNull() && size == 0 ? NullBufferSize() : size;
        guest_descriptor_queue.AddBuffer(handle, buffer.DeviceAddress(), offset, range);
    }
}

StagingBufferRef BufferCacheRuntime::UploadStagingBuffer(size_t size) {
    return staging_pool.Request(size, MemoryUsage::Upload);
}

StagingBufferRef BufferCacheRuntime::DownloadStagingBuffer(size_t size, bool deferred) {
    return staging_pool.Request(size, MemoryUsage::Download, deferred);
}

VkFormat BufferCacheRuntime::TexelBufferFormat(VideoCore::Surface::PixelFormat format) const {
    return MaxwellToVK::SurfaceFormat(device, FormatType::Buffer, false, format).format;
}

void BufferCacheRuntime::FreeDeferredStagingBuffer(StagingBufferRef& ref) {
    staging_pool.FreeDeferred(ref);
}

u64 BufferCacheRuntime::GetDeviceLocalMemory() const {
    return device.GetDeviceLocalMemory();
}

u64 BufferCacheRuntime::GetDeviceMemoryUsage() const {
    return device.GetDeviceMemoryUsage();
}

bool BufferCacheRuntime::CanReportMemoryUsage() const {
    return device.CanReportMemoryUsage();
}

u64 BufferCacheRuntime::GetBufferAllocationTail() const {
    return device.IsMoltenVK() ? MOLTENVK_BUFFER_TAIL : 0;
}

void BufferCacheRuntime::TickFrame(Common::SlotVector<Buffer>& slot_buffers) noexcept {
    multi_range_buffers.TickFrame(scheduler);
    if (!per_tick_usage) {
        for (auto it = slot_buffers.begin(); it != slot_buffers.end(); it++) {
            if (scheduler.IsFree(it->LastUsageTick())) {
                it->ResetUsageTracking();
            }
        }
    }
}

bool BufferCacheRuntime::IsFree(u64 tick) {
    return scheduler.IsFree(tick);
}

void BufferCacheRuntime::Wait(u64 tick) {
    scheduler.Wait(tick);
}

void BufferCacheRuntime::WaitSubmittedTick(u64 tick) {
    auto& master = scheduler.GetMasterSemaphore();
    if (master.IsFree(tick)) {
        return;
    }
    // The copy's submission may be deferred (Scheduler::DeferFlush): the split's front asks the
    // back for it rather than waiting for the back's next submission. If the back has stopped,
    // nothing else uses the scheduler and Wait submits it.
    if (!scheduler.IsSubmitted(tick) && VideoCommon::GpuSplit::Get().Active() &&
        !VideoCommon::GpuSplit::OnBackThread()) {
        VideoCommon::Nx2Profile::Scope scope{VideoCommon::Nx2Profile::Zone::ListSubmitWait};
        if (!scheduler.WaitSubmitted(tick)) {
            scheduler.Wait(tick);
            return;
        }
    }
    VideoCommon::Nx2Profile::Scope scope{VideoCommon::Nx2Profile::Zone::ListGpuWait};
    master.Wait(tick);
}

void BufferCacheRuntime::Finish() {
    scheduler.Finish();
}

void BufferCacheRuntime::FinishForHostRead() {
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record(HostReadBarrier);
    scheduler.Finish();
}

u64 BufferCacheRuntime::SubmitForHostRead() {
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record(HostReadBarrier);
    return scheduler.Flush();
}

u64 BufferCacheRuntime::QueueForHostRead() {
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record(HostReadBarrier);
    const u64 tick = scheduler.CurrentTick();
    if (!scheduler.DeferFlush()) {
        scheduler.Flush();
    }
    return tick;
}

void BufferCacheRuntime::WaitForHostRead(u64 tick) {
    if (scheduler.IsFree(tick)) {
        return;
    }
    // A queued tick may not be submitted yet. Only the split's back submits: other threads ask it
    // to, as for fences (InnerFence::Wait). On the back, and once it has stopped, Wait submits it.
    if (!scheduler.IsSubmitted(tick) && VideoCommon::GpuSplit::Get().Active() &&
        !VideoCommon::GpuSplit::OnBackThread() && scheduler.WaitSubmitted(tick)) {
        scheduler.GetMasterSemaphore().Wait(tick);
        return;
    }
    scheduler.Wait(tick);
}

bool BufferCacheRuntime::IsFreeNow(u64 tick) {
    if (scheduler.IsFree(tick)) {
        return true;
    }
    if (!scheduler.IsSubmitted(tick)) {
        return false;
    }
    scheduler.GetMasterSemaphore().Refresh();
    return scheduler.IsFree(tick);
}

bool BufferCacheRuntime::CanReorderUpload(const Buffer& buffer,
                                          std::span<const VideoCommon::BufferCopy> copies) {
    if (Settings::values.disable_buffer_reorder) {
        return false;
    }
    const bool can_use_upload_cmdbuf =
        std::ranges::all_of(copies, [&](const VideoCommon::BufferCopy& copy) {
            return !buffer.IsRegionUsed(copy.dst_offset, copy.size);
        });
    return can_use_upload_cmdbuf;
}

void BufferCacheRuntime::CopyBuffer(Buffer& dst_buffer, VkBuffer src_buffer,
                                    std::span<const VideoCommon::BufferCopy> copies, bool barrier,
                                    bool can_reorder_upload) {
    const VkBuffer dst_handle = dst_buffer.Handle();
    if (dst_handle == VK_NULL_HANDLE || src_buffer == VK_NULL_HANDLE) {
        return;
    }
    CopyBuffer(dst_handle, src_buffer, copies, barrier, can_reorder_upload);
    if (per_tick_usage) {
        // Close same-tick WAW inside upload_cmdbuf and prevent a later reordered upload in the
        // same tick from overtaking an earlier in-order copy to overlapping bytes.
        const u64 current_tick = master_semaphore.CurrentTick();
        for (const VideoCommon::BufferCopy& copy : copies) {
            dst_buffer.MarkUsage(copy.dst_offset, copy.size, current_tick);
        }
    }
}

void BufferCacheRuntime::CopyBuffer(VkBuffer dst_buffer, VkBuffer src_buffer,
                                    std::span<const VideoCommon::BufferCopy> copies, bool barrier,
                                    bool can_reorder_upload) {
    if (dst_buffer == VK_NULL_HANDLE || src_buffer == VK_NULL_HANDLE) {
        return;
    }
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

    if (src_buffer == staging_pool.StreamBuf() && can_reorder_upload) {
        if (copies.size() <= 4) [[likely]] {
            std::array<VkBufferCopy, 4> stack_copies;
            for (size_t i = 0; i < copies.size(); ++i) {
                stack_copies[i] = MakeBufferCopy(copies[i]);
            }
            scheduler.RecordReorderedUpload(src_buffer, dst_buffer,
                                            std::span{stack_copies.data(), copies.size()});
            return;
        }
        boost::container::small_vector<VkBufferCopy, 8> vk_copies(copies.size());
        std::ranges::transform(copies, vk_copies.begin(), MakeBufferCopy);
        scheduler.RecordReorderedUpload(src_buffer, dst_buffer, vk_copies);
        return;
    }

    // Measuring a popular game, this number never exceeds the specified size once data is warmed up
    boost::container::small_vector<VkBufferCopy, 8> vk_copies(copies.size());
    std::ranges::transform(copies, vk_copies.begin(), MakeBufferCopy);

    scheduler.RequestOutsideRenderPassOperationContext();
    if (barrier && src_buffer == staging_pool.StreamBuf() && !vk_copies.empty()) {
        // Only in-order stream uploads share barriers. Dedicated staging buffers retain their
        // normal recording path and tick-based reuse.
        scheduler.RecordUpload(src_buffer, dst_buffer,
                               std::span<const VkBufferCopy>{vk_copies.data(), vk_copies.size()});
        return;
    }
    scheduler.Record([src_buffer, dst_buffer, vk_copies, barrier](vk::CommandBuffer cmdbuf) {
        if (barrier) {
            cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT, 0, READ_BARRIER);
        }
        cmdbuf.CopyBuffer(src_buffer, dst_buffer, vk_copies);
        if (barrier) {
            // Later transfers too: a reordered upload of the same bytes in a later submission
            // has no barrier of its own before it.
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, 0, WRITE_BARRIER);
        }
    });
}

void BufferCacheRuntime::PreCopyBarrier() {
    static constexpr VkMemoryBarrier READ_BARRIER{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
    };
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([](vk::CommandBuffer cmdbuf) {
        cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, READ_BARRIER);
    });
}

void BufferCacheRuntime::PostCopyBarrier() {
    static constexpr VkMemoryBarrier WRITE_BARRIER{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
    };
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([](vk::CommandBuffer cmdbuf) {
        // Copies bracketed explicitly need the same ordering as CopyBuffer(barrier = true).
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                               vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, 0, WRITE_BARRIER);
    });
}

void BufferCacheRuntime::ClearBuffer(VkBuffer dest_buffer, u32 offset, size_t size, u32 value) {
    if (dest_buffer == VK_NULL_HANDLE) {
        return;
    }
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

    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([dest_buffer, offset, size, value](vk::CommandBuffer cmdbuf) {
        cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, READ_BARRIER);
        cmdbuf.FillBuffer(dest_buffer, offset, size, value);
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, vk::PIPELINE_STAGE_GRAPHICS_COMPUTE,
                               0, WRITE_BARRIER);
    });
}

bool BufferCacheRuntime::BindMultiRangeStorageBuffer(u64 key, bool is_written) {
    if (multi_range_sources.empty() || multi_range_total == 0) {
        return false;
    }
    const MultiRangeRef ref = multi_range_buffers.Get(device, scheduler, memory_allocator, key,
                                                     multi_range_sources, multi_range_total);
    if (ref.handle == VK_NULL_HANDLE) {
        return false;
    }
    if (is_written && !ref.sparse) {
        return false;
    }
    if (ref.needs_gather) {
        PreCopyBarrier();
        VkDeviceSize dst_offset = 0;
        for (const MultiRangeSource& source : multi_range_sources) {
            const std::array<VideoCommon::BufferCopy, 1> copy{VideoCommon::BufferCopy{
                .src_offset = u64(source.offset),
                .dst_offset = u64(dst_offset),
                .size = size_t(source.size),
            }};
            CopyBuffer(ref.handle, source.handle, copy, false);
            dst_offset += source.size;
        }
        PostCopyBarrier();
        multi_range_buffers.MarkGathered(key);
    }
    guest_descriptor_queue.AddBuffer(ref.handle, ref.address, 0, ref.size);
    return true;
}

void BufferCacheRuntime::BindIndexBuffer(PrimitiveTopology topology, IndexFormat index_format,
                                         u32 base_vertex, u32 num_indices, VkBuffer buffer,
                                         u32 offset, [[maybe_unused]] u32 size) {
    VkIndexType vk_index_type = MaxwellToVK::IndexFormat(index_format);
    VkDeviceSize vk_offset = offset;
    VkBuffer vk_buffer = buffer;
    if (topology == PrimitiveTopology::Quads || topology == PrimitiveTopology::QuadStrip) {
        vk_index_type = VK_INDEX_TYPE_UINT32;
        std::tie(vk_buffer, vk_offset) =
            quad_index_pass.Assemble(index_format, num_indices, base_vertex, buffer, offset,
                                     topology == PrimitiveTopology::QuadStrip);
    } else if (vk_index_type == VK_INDEX_TYPE_UINT8_EXT && !device.IsExtIndexTypeUint8Supported()) {
        vk_index_type = VK_INDEX_TYPE_UINT16;
        if (uint8_pass) {
            std::tie(vk_buffer, vk_offset) = uint8_pass->Assemble(num_indices, buffer, offset);
        } else if (device.GetDriverID() == VK_DRIVER_ID_QUALCOMM_PROPRIETARY) {
            ReserveNullBuffer();
            vk_buffer = *null_buffer;
            vk_offset = 0;
        }
    }
    if (vk_buffer == VK_NULL_HANDLE) {
        // Vulkan doesn't support null index buffers. Replace it with our own null buffer.
        ReserveNullBuffer();
        vk_buffer = *null_buffer;
    }
    // The same index buffer is still bound in this command buffer (PR #161): skip the rebind.
    if (!VideoCommon::Nx2Perf::Slow(VideoCommon::Nx2Perf::Site::IndexRebind)) {
        const u64 epoch = scheduler.RecordingEpoch();
        if (bound_index_valid && vk_buffer == bound_index_buffer &&
            vk_offset == bound_index_offset && vk_index_type == bound_index_type &&
            epoch == bound_index_epoch) {
            return;
        }
        bound_index_valid = true;
        bound_index_buffer = vk_buffer;
        bound_index_offset = vk_offset;
        bound_index_type = vk_index_type;
        bound_index_epoch = epoch;
    }
    if (pending_index_bind_target != nullptr && vk_offset <= (std::numeric_limits<u32>::max)()) {
        *pending_index_bind_target = PendingIndexBind{
            .buffer = vk_buffer,
            .offset = static_cast<u32>(vk_offset),
            .type = vk_index_type,
            .active = true,
        };
        return;
    }
    scheduler.Record([vk_buffer, vk_offset, vk_index_type](vk::CommandBuffer cmdbuf) {
        cmdbuf.BindIndexBuffer(vk_buffer, vk_offset, vk_index_type);
    });
}

void BufferCacheRuntime::BindHostUint8IndexBuffer(std::span<const u8> indices) {
    bound_index_valid = false;
    const auto staging = staging_pool.Request(indices.size() * sizeof(u16), MemoryUsage::Upload);
    u16* const widened = reinterpret_cast<u16*>(staging.mapped_span.data());
    std::ranges::transform(indices, widened, [](u8 index) -> u16 { return index == 0xff ? 0xffff : index; });
    scheduler.Record([buffer = staging.buffer, offset = staging.offset](vk::CommandBuffer cmdbuf) {
        cmdbuf.BindIndexBuffer(buffer, offset, VK_INDEX_TYPE_UINT16);
    });
}

void BufferCacheRuntime::BindQuadIndexBuffer(PrimitiveTopology topology, u32 first, u32 count) {
    bound_index_valid = false;
    if (count == 0) {
        ReserveNullBuffer();
        scheduler.Record([this](vk::CommandBuffer cmdbuf) {
            cmdbuf.BindIndexBuffer(*null_buffer, 0, VK_INDEX_TYPE_UINT32);
        });
        return;
    }

    if (topology == PrimitiveTopology::Quads) {
        quad_array_index_buffer->UpdateBuffer(first + count);
        quad_array_index_buffer->BindBuffer(first);
    } else if (topology == PrimitiveTopology::QuadStrip) {
        quad_strip_index_buffer->UpdateBuffer(first + count);
        quad_strip_index_buffer->BindBuffer(first);
    }
}

void BufferCacheRuntime::BindVertexBuffer(u32 index, VkBuffer buffer, u32 offset, u32 size, u32 stride) {
    if (index >= device.GetMaxVertexInputBindings()) {
        return;
    }
    if (buffer != VK_NULL_HANDLE && size != 0 && IsVertexRepacked(index)) {
        const auto repacked =
            vertex_repack_pass->Assemble(buffer, offset, size, u64{offset} + size);
        if (!repacked) {
            return;
        }
        buffer = repacked->first;
        offset = static_cast<u32>(repacked->second);
        size = static_cast<u32>((u64{size} + 68) / 69 * 72);
        stride = 72;
    }
    const bool eds = device.IsExtExtendedDynamicStateSupported();
    VkDeviceSize vk_offset{};
    VkDeviceSize vk_size{};
    VkDeviceSize vk_stride{};
    if (eds) {
        vk_offset = buffer != VK_NULL_HANDLE ? offset : 0;
        vk_size = buffer != VK_NULL_HANDLE ? size : VK_WHOLE_SIZE;
        vk_stride = stride;
    } else {
        if (!device.HasNullDescriptor() && buffer == VK_NULL_HANDLE) {
            ReserveNullBuffer();
            buffer = *null_buffer;
            offset = 0;
        }
        vk_offset = offset;
    }
    if (index < VideoCommon::NUM_VERTEX_BUFFERS) {
        const u64 epoch = scheduler.RecordingEpoch();
        if (epoch != bound_vertex_epoch) {
            bound_vertex_epoch = epoch;
            bound_vertex_valid_mask = 0;
        }
        const BoundVertexSlot slot{buffer, vk_offset, vk_size, vk_stride};
        const u32 bit = 1u << index;
        if ((bound_vertex_valid_mask & bit) != 0 && bound_vertex_slots[index] == slot) {
            return;
        }
        bound_vertex_slots[index] = slot;
        bound_vertex_valid_mask |= bit;
    }
    if (eds) {
        scheduler.Record([index, buffer, vk_offset, vk_size, vk_stride](vk::CommandBuffer cmdbuf) {
            cmdbuf.BindVertexBuffers2EXT(index, 1, &buffer, &vk_offset, &vk_size, &vk_stride);
        });
    } else {
        scheduler.Record([index, buffer, vk_offset](vk::CommandBuffer cmdbuf) {
            cmdbuf.BindVertexBuffer(index, buffer, vk_offset);
        });
    }
}

void BufferCacheRuntime::OnBufferCreated(DAddr device_addr, u64 size) {
    if (!query_cache || in_on_buffer_created || size == 0 ||
        !VideoCommon::GpuSplit::OwnsScheduler() ||
        !query_cache->HasCachedPages(device_addr, size)) [[likely]] {
        return;
    }
    in_on_buffer_created = true;
    SCOPE_EXIT {
        in_on_buffer_created = false;
    };
    query_cache->OnBufferCreated(device_addr, size);
}

void BufferCacheRuntime::EmitDirtyVertexBuffers(u32 first_binding, u32 dirty_count, bool eds) {
    if (dirty_count == 1) {
        const BoundVertexSlot& slot = bound_vertex_slots[first_binding];
        const VkBuffer buffer = slot.buffer;
        const VkDeviceSize offset = slot.offset;
        if (eds) {
            const VkDeviceSize size = slot.size;
            const VkDeviceSize stride = slot.stride;
            scheduler.Record([first_binding, buffer, offset, size,
                              stride](vk::CommandBuffer cmdbuf) {
                cmdbuf.BindVertexBuffers2EXT(first_binding, 1, &buffer, &offset, &size, &stride);
            });
        } else {
            scheduler.Record([first_binding, buffer, offset](vk::CommandBuffer cmdbuf) {
                cmdbuf.BindVertexBuffer(first_binding, buffer, offset);
            });
        }
        return;
    }

    auto record_packed = [&]<u32 N>() {
        if (eds) {
            struct PackedEds {
                std::array<VkBuffer, N> buffers;
                std::array<VkDeviceSize, N> offsets;
                std::array<VkDeviceSize, N> sizes;
                std::array<VkDeviceSize, N> strides;
                u32 first_binding;
                u32 count;
            };
            PackedEds packed;
            packed.first_binding = first_binding;
            packed.count = dirty_count;
            for (u32 i = 0; i < dirty_count; ++i) {
                const BoundVertexSlot& slot = bound_vertex_slots[first_binding + i];
                packed.buffers[i] = slot.buffer;
                packed.offsets[i] = slot.offset;
                packed.sizes[i] = slot.size;
                packed.strides[i] = slot.stride;
            }
            scheduler.Record([packed](vk::CommandBuffer cmdbuf) {
                cmdbuf.BindVertexBuffers2EXT(packed.first_binding, packed.count,
                                             packed.buffers.data(), packed.offsets.data(),
                                             packed.sizes.data(), packed.strides.data());
            });
        } else {
            struct PackedBasic {
                std::array<VkBuffer, N> buffers;
                std::array<VkDeviceSize, N> offsets;
                u32 first_binding;
                u32 count;
            };
            PackedBasic packed;
            packed.first_binding = first_binding;
            packed.count = dirty_count;
            for (u32 i = 0; i < dirty_count; ++i) {
                const BoundVertexSlot& slot = bound_vertex_slots[first_binding + i];
                packed.buffers[i] = slot.buffer;
                packed.offsets[i] = slot.offset;
            }
            scheduler.Record([packed](vk::CommandBuffer cmdbuf) {
                cmdbuf.BindVertexBuffers(packed.first_binding, packed.count, packed.buffers.data(),
                                         packed.offsets.data());
            });
        }
    };
    if (dirty_count <= 2) {
        record_packed.template operator()<2>();
    } else if (dirty_count <= 4) {
        record_packed.template operator()<4>();
    } else if (dirty_count <= 6) {
        record_packed.template operator()<6>();
    } else if (dirty_count <= 8) {
        record_packed.template operator()<8>();
    } else if (dirty_count <= 16) {
        record_packed.template operator()<16>();
    } else {
        record_packed.template operator()<VideoCommon::NUM_VERTEX_BUFFERS>();
    }
}

void BufferCacheRuntime::BindVertexBuffersDirect(u32 min_index, u32 count, Buffer* const* buffers,
                                                 const u32* offsets, const u32* sizes,
                                                 const u32* strides) {
    const u32 device_max =
        (std::min<u32>)(device.GetMaxVertexInputBindings(), VideoCommon::NUM_VERTEX_BUFFERS);
    const u32 min_binding = (std::min)(min_index, device_max);
    const u32 max_binding = (std::min)(min_index + count, device_max);
    const u32 binding_count = max_binding - min_binding;
    if (binding_count == 0) {
        return;
    }
    const bool eds = device.IsExtExtendedDynamicStateSupported();
    const bool has_null = device.HasNullDescriptor();
    const u32 repack_mask = vertex_repack_mask;
    const u64 epoch = scheduler.RecordingEpoch();
    if (epoch != bound_vertex_epoch) {
        bound_vertex_epoch = epoch;
        bound_vertex_valid_mask = 0;
    }

    u32 first_dirty = binding_count;
    u32 last_dirty = 0;
    for (u32 i = 0; i < binding_count; ++i) {
        Buffer* const buf = buffers[i];
        VkBuffer handle = buf->Handle();
        VkDeviceSize offset = offsets[i];
        VkDeviceSize size = sizes[i];
        VkDeviceSize stride = strides[i];
        if (handle == VK_NULL_HANDLE) [[unlikely]] {
            offset = 0;
            size = VK_WHOLE_SIZE;
            if (!has_null) {
                ReserveNullBuffer();
                handle = *null_buffer;
            }
        }
        const u32 slot_idx = min_binding + i;
        const u32 bit = 1u << slot_idx;
        if ((repack_mask & bit) != 0 && handle != VK_NULL_HANDLE && stride == 69 && size > 0)
            [[unlikely]] {
            const auto repacked = vertex_repack_pass->Assemble(
                handle, static_cast<u32>(offset), static_cast<u32>(size), buf->SizeBytes());
            if (repacked) {
                handle = repacked->first;
                offset = repacked->second;
                size = (size + 68) / 69 * 72;
                stride = 72;
                static bool reported = false;
                if (!reported) {
                    LOG_INFO(Render_Vulkan, "GPU vertex repacking active: 69 -> 72 bytes");
                    reported = true;
                }
            }
        }
        const BoundVertexSlot slot{handle, offset, eds ? size : 0, eds ? stride : 0};
        if ((bound_vertex_valid_mask & bit) != 0 && bound_vertex_slots[slot_idx] == slot) {
            continue;
        }
        bound_vertex_slots[slot_idx] = slot;
        bound_vertex_valid_mask |= bit;
        if (first_dirty == binding_count) {
            first_dirty = i;
        }
        last_dirty = i;
    }
    if (first_dirty == binding_count) {
        return;
    }
    EmitDirtyVertexBuffers(min_binding + first_dirty, last_dirty - first_dirty + 1, eds);
}

void BufferCacheRuntime::BindVertexBuffers(VideoCommon::HostBindings<Buffer>& bindings) {
    const u32 device_max =
        (std::min<u32>)(device.GetMaxVertexInputBindings(), VideoCommon::NUM_VERTEX_BUFFERS);
    const u32 min_binding = (std::min)(bindings.min_index, device_max);
    const u32 max_binding = (std::min)(bindings.max_index, device_max);
    const u32 binding_count = max_binding - min_binding;
    if (binding_count == 0) {
        return;
    }
    const bool eds = device.IsExtExtendedDynamicStateSupported();
    const bool has_null = device.HasNullDescriptor();
    const u32 repack_mask = vertex_repack_mask;
    const u64 epoch = scheduler.RecordingEpoch();
    if (epoch != bound_vertex_epoch) {
        bound_vertex_epoch = epoch;
        bound_vertex_valid_mask = 0;
    }

    u32 first_dirty = binding_count;
    u32 last_dirty = 0;
    for (u32 i = 0; i < binding_count; ++i) {
        auto handle = bindings.buffers[i]->Handle();
        VkDeviceSize offset = bindings.offsets[i];
        VkDeviceSize size = bindings.sizes[i];
        VkDeviceSize stride = bindings.strides[i];
        if (handle == VK_NULL_HANDLE) [[unlikely]] {
            offset = 0;
            size = VK_WHOLE_SIZE;
            if (!has_null) {
                ReserveNullBuffer();
                handle = *null_buffer;
            }
        }
        const u32 slot_idx = min_binding + i;
        const u32 bit = 1u << slot_idx;
        if ((repack_mask & bit) != 0 && handle != VK_NULL_HANDLE && stride == 69 && size > 0)
            [[unlikely]] {
            const auto repacked = vertex_repack_pass->Assemble(
                handle, static_cast<u32>(offset), static_cast<u32>(size),
                bindings.buffers[i]->SizeBytes());
            if (repacked) {
                handle = repacked->first;
                offset = repacked->second;
                size = (size + 68) / 69 * 72;
                stride = 72;
                static bool reported = false;
                if (!reported) {
                    LOG_INFO(Render_Vulkan, "GPU vertex repacking active: 69 -> 72 bytes");
                    reported = true;
                }
            }
        }
        const BoundVertexSlot slot{handle, offset, eds ? size : 0, eds ? stride : 0};
        if ((bound_vertex_valid_mask & bit) != 0 && bound_vertex_slots[slot_idx] == slot) {
            continue;
        }
        bound_vertex_slots[slot_idx] = slot;
        bound_vertex_valid_mask |= bit;
        if (first_dirty == binding_count) {
            first_dirty = i;
        }
        last_dirty = i;
    }
    if (first_dirty == binding_count) {
        return;
    }

    EmitDirtyVertexBuffers(min_binding + first_dirty, last_dirty - first_dirty + 1, eds);
}

void BufferCacheRuntime::BindTransformFeedbackBuffer(u32 index, VkBuffer buffer, u32 offset,
                                                     u32 size) {
    if (!device.IsExtTransformFeedbackSupported()) {
        // Already logged in the rasterizer
        return;
    }
    if (buffer == VK_NULL_HANDLE) {
        // Vulkan doesn't support null transform feedback buffers.
        // Replace it with our own null buffer.
        ReserveNullBuffer();
        buffer = *null_buffer;
        offset = 0;
        size = 0;
    }
    scheduler.Record([index, buffer, offset, size](vk::CommandBuffer cmdbuf) {
        const VkDeviceSize vk_offset = offset;
        const VkDeviceSize vk_size = size;
        cmdbuf.BindTransformFeedbackBuffersEXT(index, 1, &buffer, &vk_offset, &vk_size);
    });
}

void BufferCacheRuntime::BindTransformFeedbackBuffers(VideoCommon::HostBindings<Buffer>& bindings) {
    if (!device.IsExtTransformFeedbackSupported()) {
        // Already logged in the rasterizer
        return;
    }
    boost::container::static_vector<VkBuffer, VideoCommon::NUM_VERTEX_BUFFERS> buffer_handles(bindings.buffers.size());
    for (u32 i = 0; i < bindings.buffers.size(); ++i) {
        auto handle = bindings.buffers[i]->Handle();
        if (handle == VK_NULL_HANDLE) {
            ReserveNullBuffer();
            handle = *null_buffer;
            bindings.offsets[i] = 0;
            bindings.sizes[i] = 0;
        }
        buffer_handles[i] = handle;
    }
    scheduler.Record([bindings_ = std::move(bindings), buffer_handles_ = std::move(buffer_handles)](vk::CommandBuffer cmdbuf) {
        cmdbuf.BindTransformFeedbackBuffersEXT(0, u32(buffer_handles_.size()), buffer_handles_.data(), bindings_.offsets.data(), bindings_.sizes.data());
    });
}

void BufferCacheRuntime::ReserveNullBuffer() {
    if (!null_buffer) {
        null_buffer = CreateNullBuffer();
    }
}

VkDeviceSize BufferCacheRuntime::NullBufferSize() const {
    return device.IsMoltenVK() ? MOLTENVK_BUFFER_TAIL : 4;
}

vk::Buffer BufferCacheRuntime::CreateNullBuffer() {
    VkBufferCreateInfo create_info{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = NullBufferSize(),
        .usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
                 VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    if (device.IsExtTransformFeedbackSupported()) {
        create_info.usage |= VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT;
    }
    if (device.IsBufferDeviceAddressSupported()) {
        create_info.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }
    vk::Buffer ret = memory_allocator.CreateBuffer(create_info, MemoryUsage::DeviceLocal);
    if (device.NamesObjects()) {
        ret.SetObjectNameEXT("Null buffer");
    }

    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([buffer = *ret](vk::CommandBuffer cmdbuf) {
        cmdbuf.FillBuffer(buffer, 0, VK_WHOLE_SIZE, 0);
        const VkMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
                             VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT |
                             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               0, barrier);
    });

    return ret;
}

} // namespace Vulkan
