// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <deque>
#include <limits>
#include <source_location>
#include <utility>

#include <boost/container/small_vector.hpp>

#include "video_core/buffer_cache/buffer_cache_base.h"
#include "video_core/buffer_cache/memory_tracker_base.h"
#include "video_core/buffer_cache/texel_view_cache.h"
#include "video_core/buffer_cache/usage_tracker.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/gpu_split.h"
#include "video_core/renderer_vulkan/nx2_list_slots.h"
#include "video_core/renderer_vulkan/vk_buffer_arena.h"
#include "video_core/renderer_vulkan/vk_compute_pass.h"
#include "video_core/renderer_vulkan/vk_master_semaphore.h"
#include "video_core/renderer_vulkan/vk_multi_range_buffer.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/surface.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace VideoCommon {
template <typename Traits>
class QueryCacheBase;
}

namespace Vulkan {

class Device;
class DescriptorPool;
class Scheduler;
struct HostVertexBinding;
struct QueryCacheParams;

class BufferCacheRuntime;

struct PendingIndexBind {
    VkBuffer buffer{VK_NULL_HANDLE};
    u32 offset{0};
    VkIndexType type{VK_INDEX_TYPE_UINT16};
    bool active{false};
};

class Buffer : public VideoCommon::BufferBase {
public:
    explicit Buffer(BufferCacheRuntime&, VideoCommon::NullBufferParams null_params);
    explicit Buffer(BufferCacheRuntime& runtime, VAddr cpu_addr_, u64 size_bytes_,
                    bool sparse_compatible_);

    /// A texel buffer view a binding will use, with the stamp it refreshes where its binding is
    /// recorded, since a tick can complete in between.
    using TexelView = VideoCommon::TexelViewCache<vk::BufferView>::BoundView;

    [[nodiscard]] TexelView View(VkDeviceSize offset, VkDeviceSize size, VkFormat format);

    [[nodiscard]] VkBuffer Handle() const noexcept {
        return raw_handle;
    }

    /// True for the buffer cache's null buffer slot, which unmapped bindings share.
    [[nodiscard]] bool IsNull() const noexcept {
        return is_null || raw_handle == VK_NULL_HANDLE;
    }

    [[nodiscard]] VkDeviceAddress DeviceAddress() const noexcept {
        return device_address;
    }

    [[nodiscard]] bool IsSparseCompatible() const noexcept {
        return sparse_compatible;
    }

    [[nodiscard]] vk::MemoryLocation Location() const noexcept {
        return buffer.Location();
    }

    [[nodiscard]] bool IsRegionUsed(u64 offset, u64 size) const noexcept {
        if (!per_tick_usage) {
            return tracker.IsUsed(offset, size);
        }
        if (size == 0 || usage_tick != master_semaphore->CurrentTick()) {
            return false;
        }
        return IsRegionUsedCurrentTick(offset, size);
    }

#if defined(__clang__) || defined(__GNUC__)
    [[gnu::always_inline]] inline
#elif defined(_MSC_VER)
    __forceinline
#else
    inline
#endif
    void MarkUsage(u64 offset, u64 size, u64 current_tick) noexcept {
        const u64 end = size > (~u64{0} - offset) ? ~u64{0} : offset + size;
        if (usage_tick == current_tick) [[likely]] {
            if (size == 0 || (offset >= last_mark_begin && end <= last_mark_end)) [[likely]] {
                return;
            }
            if (offset >= prev_mark_begin && end <= prev_mark_end) [[likely]] {
                std::swap(last_mark_begin, prev_mark_begin);
                std::swap(last_mark_end, prev_mark_end);
                return;
            }
            if (num_small_ranges != 0) [[likely]] {
                auto& tail = small_ranges[num_small_ranges - 1];
                if (offset >= tail.first && offset <= tail.second) {
                    if (end > tail.second) {
                        tail.second = end;
                    }
                    if (last_mark_begin != tail.first) {
                        prev_mark_begin = last_mark_begin;
                        prev_mark_end = last_mark_end;
                    }
                    last_mark_begin = tail.first;
                    last_mark_end = tail.second;
                    return;
                }
            }
        }
        MarkUsageSlow(offset, size, current_tick);
    }

    void MarkUsage(u64 offset, u64 size) noexcept {
        MarkUsage(offset, size, master_semaphore->CurrentTick());
    }

    void ResetUsageTracking() noexcept {
        usage_tick = 0;
        last_mark_begin = 0;
        last_mark_end = 0;
        prev_mark_begin = 0;
        prev_mark_end = 0;
        num_large_ranges = 0;
        num_small_ranges = 0;
        if (!per_tick_usage || tracker_dirty) {
            tracker.Reset();
            tracker_dirty = false;
        }
    }

    [[nodiscard]] u64 LastUsageTick() const noexcept {
        return last_usage_tick;
    }

    [[nodiscard]] std::span<const u8> Mapped() const noexcept {
        return buffer.IsHostCoherent() ? buffer.Mapped() : std::span<const u8>{};
    }

    operator VkBuffer() const noexcept {
        return raw_handle;
    }

private:
    static constexpr u32 MAX_LARGE_RANGES = 8;
    static constexpr u32 MAX_SMALL_RANGES = 64;
    static constexpr u64 LARGE_RANGE_THRESHOLD = 256ULL * 1024ULL;

    struct BufferView {
        u32 offset;
        u32 size;
        VideoCore::Surface::PixelFormat format;
        vk::BufferView handle;
    };

    [[nodiscard]] bool IsRegionUsedCurrentTick(u64 offset, u64 size) const noexcept;
    void MarkUsageSlow(u64 offset, u64 size, u64 current_tick) noexcept;

    // Hot per-draw fields packed into cache line 0 (64 bytes):
    VkBuffer raw_handle{VK_NULL_HANDLE};
    VkDeviceAddress device_address{};
    u64 usage_tick{};
    u64 last_mark_begin{};
    u64 last_mark_end{};
    u64 last_usage_tick{};
    const MasterSemaphore* master_semaphore{};
    u32 num_large_ranges{};
    bool is_null{};
    bool per_tick_usage{};
    bool tracker_dirty{};
    bool sparse_compatible{};

    // Cold fields below:
    u32 num_small_ranges{};
    u64 prev_mark_begin{};
    u64 prev_mark_end{};
    const Device* device{};
    BufferCacheRuntime* runtime{};
    const BufferArena* arena{};
    vk::Buffer buffer;
    VideoCommon::TexelViewCache<vk::BufferView> views;
    VideoCommon::UsageTracker tracker;
    std::array<std::pair<u64, u64>, MAX_LARGE_RANGES> large_ranges{};
    std::array<std::pair<u64, u64>, MAX_SMALL_RANGES> small_ranges{};
};

class QuadArrayIndexBuffer;
class QuadStripIndexBuffer;

class BufferCacheRuntime {
    friend Buffer;

    using PrimitiveTopology = Tegra::Engines::Maxwell3D::Regs::PrimitiveTopology;
    using IndexFormat = Tegra::Engines::Maxwell3D::Regs::IndexFormat;

public:
    explicit BufferCacheRuntime(const Device& device_, MemoryAllocator& memory_manager_,
                                Scheduler& scheduler_, StagingBufferPool& staging_pool_,
                                GuestDescriptorQueue& guest_descriptor_queue,
                                ComputePassDescriptorQueue& compute_pass_descriptor_queue,
                                DescriptorPool& descriptor_pool);

    void TickFrame(Common::SlotVector<Buffer>& slot_buffers) noexcept;

    /// Returns the mask of bindings whose repacked state changed.
    u32 SetVertexRepackLayout(const Tegra::Engines::Maxwell3D::Regs& regs, bool dynamic_input);

    bool IsVertexRepacked(u32 binding) const {
        return (vertex_repack_mask & (1U << binding)) != 0;
    }

    [[nodiscard]] u32 VertexRepackMask() const noexcept {
        return vertex_repack_mask;
    }

    bool AnyVertexRepacked() const {
        return vertex_repack_mask != 0;
    }

    /// EDEN_NX2_RENDER_UNLEND: where buffer bindings go, the back's capture queue while it runs an
    /// unlent draw's buffer half.
    GuestDescriptorQueue* SwapDescriptorQueue(GuestDescriptorQueue* queue) noexcept {
        return std::exchange(guest_descriptor_queue, queue);
    }

    [[nodiscard]] BufferArena& Arena() noexcept {
        return arena;
    }

    /// Retires a swept texel buffer view for delayed destruction.
    void RetireTexelView(vk::BufferView&& view) {
        retired_texel_views.Push(std::move(view));
    }

    /// The back collects buffer commands for GPURender to play (EDEN_NX2_RENDER_UNLEND).
    [[nodiscard]] static bool CollectsCommands() noexcept {
        return BufferArena::Collecting();
    }

    /// Scheduler::CurrentTick, inline: the stream uniform reuse asks for it on every small
    /// uniform buffer bind.
    u64 CurrentTick() const noexcept {
        return master_semaphore.CurrentTick();
    }

    bool IsFree(u64 tick);

    void Wait(u64 tick);

    /// Waits for a submitted tick without flushing: safe on threads other than the GPU thread.
    void WaitSubmittedTick(u64 tick);

    void Finish();

    void FinishForHostRead();

    /// FinishForHostRead without the wait: submits, and returns the tick to wait for.
    u64 SubmitForHostRead();

    /// SubmitForHostRead without the submission: the copies go with the GPU thread's next one, as
    /// a fence's do (Scheduler::DeferFlush). Returns the tick they go in.
    u64 QueueForHostRead();

    /// Waits for a SubmitForHostRead or QueueForHostRead tick, on any thread.
    void WaitForHostRead(u64 tick);

    /// Whether the host GPU completed `tick`, asking it when the tick is submitted but not known
    /// to be done.
    [[nodiscard]] bool IsFreeNow(u64 tick);

    u64 GetDeviceLocalMemory() const;

    u64 GetDeviceMemoryUsage() const;

    bool CanReportMemoryUsage() const;

    /// Bytes each cached buffer allocates past its size.
    u64 GetBufferAllocationTail() const;

    [[nodiscard]] u32 GetUniformBufferAlignment() const noexcept {
        return uniform_buffer_alignment;
    }

    [[nodiscard]] u32 GetStorageBufferAlignment() const noexcept {
        return storage_buffer_alignment;
    }

    /// Largest range a storage buffer binding may have
    [[nodiscard]] u64 GetMaxStorageBufferRange() const noexcept {
        return max_storage_buffer_range;
    }

    [[nodiscard]] StagingBufferRef UploadStagingBuffer(size_t size);

    [[nodiscard]] StagingBufferRef DownloadStagingBuffer(size_t size, bool deferred = false);

    bool CanReorderUpload(Buffer& buffer, std::span<const VideoCommon::BufferCopy> copies);

    void FreeDeferredStagingBuffer(StagingBufferRef& ref);

    void PreCopyBarrier();

    void CopyBuffer(VkBuffer dst_buffer, VkBuffer src_buffer,
                    std::span<const VideoCommon::BufferCopy> copies, bool barrier,
                    bool can_reorder_upload = false,
                    std::source_location location = std::source_location::current());

    void CopyBuffer(Buffer& dst_buffer, VkBuffer src_buffer,
                    std::span<const VideoCommon::BufferCopy> copies, bool barrier,
                    bool can_reorder_upload = false);

    void PostCopyBarrier();

    void ClearBuffer(VkBuffer dest_buffer, u32 offset, size_t size, u32 value);

    void SetPendingIndexBindTarget(PendingIndexBind* target) noexcept {
        pending_index_bind_target = target;
    }

    void SetCacheFilterEpoch(std::atomic<u64>* epoch) noexcept {
        cache_filter_epoch = epoch;
    }

    void SetQueryCache(VideoCommon::QueryCacheBase<QueryCacheParams>* query_cache_) noexcept {
        query_cache = query_cache_;
    }

    void OnBufferCreated(DAddr device_addr, u64 size);

    void BindIndexBuffer(PrimitiveTopology topology, IndexFormat index_format, u32 num_indices,
                         u32 base_vertex, VkBuffer buffer, u32 offset, u32 size);

    void BindQuadIndexBuffer(PrimitiveTopology topology, u32 first, u32 count);

    bool WidensUint8IndicesOnHost() const {
        return device.IsMoltenVK() && !device.IsExtIndexTypeUint8Supported();
    }

    void BindHostUint8IndexBuffer(std::span<const u8> indices);

    void BindVertexBuffer(u32 index, VkBuffer buffer, u32 offset, u32 size, u32 stride);

    void BindVertexBuffers(VideoCommon::HostBindings<Buffer>& bindings);

    void BindVertexBuffersDirect(u32 min_index, u32 count, Buffer* const* buffers,
                                 const u32* offsets, const u32* sizes, const u32* strides);

    void BindTransformFeedbackBuffer(u32 index, VkBuffer buffer, u32 offset, u32 size);

    void BindTransformFeedbackBuffers(VideoCommon::HostBindings<Buffer>& bindings);

    /// This and the two members below are the hooks of VideoCommon::StreamUniformReusable
    /// (buffer_cache/uniform_stream_reuse.h).
    struct StreamUniformRef {
        VkBuffer buffer;
        VkDeviceAddress device_address; // base of `buffer`, 0 without buffer device address
        u32 offset;
    };

    std::span<u8> BindMappedUniformBuffer([[maybe_unused]] size_t stage,
                                          [[maybe_unused]] u32 binding_index,
                                          u32 size) {
        const StagingBufferRef ref = UploadPool().Request(size, MemoryUsage::Upload);
        last_stream_uniform = StreamUniformRef{
            .buffer = ref.buffer,
            .device_address = ref.device_address,
            .offset = static_cast<u32>(ref.offset),
        };
        RebindStreamUniform(last_stream_uniform, size);
        return ref.mapped_span;
    }

    /// The allocation of the latest BindMappedUniformBuffer call.
    [[nodiscard]] StreamUniformRef LastStreamUniformRef() const noexcept {
        return last_stream_uniform;
    }

    /// GPU-written list words the host GPU took over (Nx2ListIndirect), owed in [device_addr,
    /// +size), which `reader` reads from `buffer` at `offset`, filled already: the slot words go
    /// over the placeholders. `read(device)`: guest memory's word. Whether any went over them.
    template <typename Read>
    bool Nx2PatchOwed(DAddr device_addr, u32 size, VkBuffer buffer, u64 offset, Read&& read,
                      Tegra::Nx2ListIndirect::OwedReader reader) {
        if (!nx2_list_slots.HasOwed()) {
            return false;
        }
        if (BufferArena::Collecting()) {
            // An unlent draw's buffer half: the copies go in its packet, after its uploads. The
            // slot stays pinned until a landing, which runs with the back parked, after GPURender
            // played the packet.
            const bool patched = nx2_list_slots.Patch(
                device_addr, size, buffer, offset, read, reader,
                [this](VkBuffer src, VkBuffer dst, std::span<const VkBufferCopy> copies) {
                    arena.OutsideRenderPass();
                    arena.Copy(src, dst, copies, BufferArena::CopyMode::Plain, true);
                });
            if (patched) {
                VideoCommon::GpuSplit::Get().NoteUnlentPatch();
            }
            return patched;
        }
        const BufferArena::ImmediateScope immediate{arena};
        return nx2_list_slots.Patch(
            device_addr, size, buffer, offset, read, reader,
            [this](VkBuffer src, VkBuffer dst, std::span<const VkBufferCopy> copies) {
                nx2_list_slots.RecordCopies(src, dst, copies);
            });
    }

    /// Whether any owed list words exist (Nx2ListIndirect).
    [[nodiscard]] bool Nx2HasOwed() const noexcept {
        return nx2_list_slots.HasOwed();
    }

    /// Whether [device_addr, +size) holds owed list words (Nx2ListIndirect).
    [[nodiscard]] bool Nx2Owes(DAddr device_addr, u64 size) const {
        return nx2_list_slots.Owes(device_addr, size);
    }

    /// The host GPU wrote [device_addr, +size): the owed list words there are owed no more.
    void Nx2ForgetOwed(DAddr device_addr, u64 size) {
        if (nx2_list_slots.HasOwed()) {
            nx2_list_slots.Forget(device_addr, size);
        }
    }

    /// Lands the owed list words in [device_addr, +size) at once for `reader` (Nx2ListIndirect,
    /// Nx2ListSlots::LandRange): submits and waits for the host GPU if it has to.
    template <typename Land>
    void Nx2LandOwed(DAddr device_addr, u64 size, Tegra::Nx2ListIndirect::OwedReader reader,
                     Land&& land) {
        if (nx2_list_slots.HasOwed()) {
            const BufferArena::ImmediateScope immediate{arena};
            nx2_list_slots.LandRange(device_addr, size, reader, land);
        }
    }

    /// [first word, end of the last) of the owed list words in [device_addr, +size).
    [[nodiscard]] std::optional<std::pair<DAddr, DAddr>> Nx2OwedSpan(DAddr device_addr,
                                                                     u64 size) const {
        return nx2_list_slots.OwedSpan(device_addr, size);
    }

    /// The slots of GPU-written list words (Nx2ListIndirect).
    [[nodiscard]] Nx2ListSlots& Nx2Slots() noexcept {
        return nx2_list_slots;
    }

    /// Adds `ref` to the descriptor payload exactly as BindMappedUniformBuffer did when it made
    /// the allocation (it is the very same call). The caller guarantees the allocation is still
    /// live: made on the scheduler tick that is current now, so the staging pool has not recycled
    /// it and the GPU has not even started on it.
    void RebindStreamUniform(const StreamUniformRef& ref, u32 size) {
        guest_descriptor_queue->AddBuffer(ref.buffer, ref.device_address, ref.offset, size);
    }

    [[nodiscard]] VkDeviceSize SparseAlignmentFor(bool sparse_compatible) const noexcept {
        if (!sparse_compatible || !multi_range_buffers.use_sparse) {
            return 0;
        }
        return multi_range_buffers.block_size;
    }

    [[nodiscard]] bool PrefersSparseSources() const noexcept {
        return multi_range_buffers.use_sparse;
    }

    void ResetMultiRange() noexcept {
        multi_range_sources.clear();
        multi_range_total = 0;
    }

    void PushMultiRangeSource(const Buffer& buffer, u32 offset, u32 size) {
        const vk::MemoryLocation location = buffer.Location();
        multi_range_sources.push_back(MultiRangeSource{
            .handle = buffer.Handle(),
            .memory = location.memory,
            .memory_offset = location.offset,
            .offset = offset,
            .size = size,
            .write_tick = buffer.getWriteTick(),
            .memory_type = location.memory_type,
        });
        multi_range_total += size;
    }

    bool BindMultiRangeStorageBuffer(u64 key, bool is_written);

    void InvalidateMultiRange(u64 key) {
        multi_range_buffers.Invalidate(key);
    }

    [[nodiscard]] bool RetireBufferIfSparseSource(Buffer& buffer);

    /// Call after GPU work finishes, before the live buffer cache destroys its sources.
    void ClearMultiRangeBuffers() {
        multi_range_buffers.Clear();
    }

#if defined(__clang__) || defined(__GNUC__)
    [[gnu::always_inline]] inline
#elif defined(_MSC_VER)
    __forceinline
#else
    inline
#endif
    void BindUniformBuffer(const Buffer& buffer, u32 offset, u32 size) {
        BindBuffer(buffer, offset, size);
    }

#if defined(__clang__) || defined(__GNUC__)
    [[gnu::always_inline]] inline
#elif defined(_MSC_VER)
    __forceinline
#else
    inline
#endif
    void BindStorageBuffer(const Buffer& buffer, u32 offset, u32 size,
                           [[maybe_unused]] bool is_written) {
        BindBuffer(buffer, offset, size);
    }

    void BindTextureBuffer(Buffer& buffer, u32 offset, u32 size,
                           VideoCore::Surface::PixelFormat format);

    bool ShouldLimitDynamicStorageBuffers() const {
        return limit_dynamic_storage_buffers;
    }

    u32 GetMaxDynamicStorageBuffers() const {
        return max_dynamic_storage_buffers;
    }

private:
#if defined(__clang__) || defined(__GNUC__)
    [[gnu::noinline, gnu::cold]]
#elif defined(_MSC_VER)
    __declspec(noinline)
#endif
    void BindBufferSlow(const Buffer& buffer, u32 offset, u32 size);

#if defined(__clang__) || defined(__GNUC__)
    [[gnu::always_inline]] inline
#elif defined(_MSC_VER)
    __forceinline
#else
    inline
#endif
    void BindBuffer(const Buffer& buffer, u32 offset, u32 size) {
        const VkBuffer handle = buffer.Handle();
        if (handle != VK_NULL_HANDLE && (size != 0 || !buffer.IsNull())) [[likely]] {
            guest_descriptor_queue->AddBuffer(handle, buffer.DeviceAddress(), offset, size);
            return;
        }
        BindBufferSlow(buffer, offset, size);
    }

    /// Buffer uploads and the uniform stream: the buffer side's own pool with the arena on.
    [[nodiscard]] StagingBufferPool& UploadPool() noexcept {
        return upload_pool ? *upload_pool : staging_pool;
    }

    void ReserveNullBuffer();
    vk::Buffer CreateNullBuffer();
    VkDeviceSize NullBufferSize() const;
    void EmitDirtyVertexBuffers(u32 first_binding, u32 dirty_count, bool eds);

    const Device& device;
    MemoryAllocator& memory_allocator;
    Scheduler& scheduler;
    const MasterSemaphore& master_semaphore; ///< The scheduler's, for CurrentTick
    StagingBufferPool& staging_pool;
    GuestDescriptorQueue* guest_descriptor_queue;
    BufferArena arena;
    std::unique_ptr<StagingBufferPool> upload_pool;

    const u32 uniform_buffer_alignment;
    const u32 storage_buffer_alignment;
    const u64 max_storage_buffer_range;

    std::shared_ptr<QuadArrayIndexBuffer> quad_array_index_buffer;
    std::shared_ptr<QuadStripIndexBuffer> quad_strip_index_buffer;

    vk::Buffer null_buffer;

    std::unique_ptr<Uint8Pass> uint8_pass;
    std::unique_ptr<VertexRepackPass> vertex_repack_pass;
    u32 vertex_repack_mask{};
    bool static_vertex_repack{};
    QuadIndexedPass quad_index_pass;

    struct RetiredSparseSource {
        Buffer buffer;
        std::optional<u64> tick{};
    };
    std::deque<RetiredSparseSource> retired_sparse_sources;

    /// Swept texel buffer views keep their driver objects this many frame ticks before they are
    /// destroyed, so a view a draw still reads cannot be freed by a sweep that ran a tick early.
    static constexpr size_t TEXEL_VIEW_TICKS_TO_DESTROY = 8;
    VideoCommon::DelayedDestructionRing<vk::BufferView, TEXEL_VIEW_TICKS_TO_DESTROY>
        retired_texel_views;

    MultiRangeBufferCache multi_range_buffers;
    boost::container::small_vector<MultiRangeSource, 16> multi_range_sources;
    VkDeviceSize multi_range_total{};

    StreamUniformRef last_stream_uniform{};

    bool limit_dynamic_storage_buffers = false;
    u32 max_dynamic_storage_buffers = (std::numeric_limits<u32>::max)();
    bool per_tick_usage{};

    /// The index buffer BindIndexBuffer recorded last, at scheduler recording epoch bound_index_epoch.
    VkBuffer bound_index_buffer = VK_NULL_HANDLE;
    VkDeviceSize bound_index_offset = 0;
    VkIndexType bound_index_type = VK_INDEX_TYPE_UINT32;
    u64 bound_index_epoch = 0;
    bool bound_index_valid = false;

    /// Last recorded vertex buffer bindings per slot at bound_vertex_epoch.
    struct BoundVertexSlot {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        VkDeviceSize size = 0;
        VkDeviceSize stride = 0;

        bool operator==(const BoundVertexSlot&) const noexcept = default;
    };
    static_assert(VideoCommon::NUM_VERTEX_BUFFERS <= 32);
    std::array<BoundVertexSlot, VideoCommon::NUM_VERTEX_BUFFERS> bound_vertex_slots{};
    u32 bound_vertex_valid_mask = 0;
    u64 bound_vertex_epoch = 0;

    PendingIndexBind* pending_index_bind_target{nullptr};
    std::atomic<u64>* cache_filter_epoch{nullptr};
    VideoCommon::QueryCacheBase<QueryCacheParams>* query_cache{nullptr};
    bool in_on_buffer_created{false};

    Nx2ListSlots nx2_list_slots{memory_allocator, scheduler, arena};
};

struct BufferCacheParams {
    using Runtime = Vulkan::BufferCacheRuntime;
    using Buffer = Vulkan::Buffer;
    using Async_Buffer = Vulkan::StagingBufferRef;
    using MemoryTracker = VideoCommon::MemoryTrackerBase<Tegra::MaxwellDeviceMemoryManager>;

    static constexpr bool IS_OPENGL = false;
    static constexpr bool HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS = false;
    static constexpr bool HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT = false;
    static constexpr bool NEEDS_BIND_UNIFORM_INDEX = false;
    static constexpr bool NEEDS_BIND_STORAGE_INDEX = false;
    static constexpr bool USE_MEMORY_MAPS = true;
    static constexpr bool SEPARATE_IMAGE_BUFFER_BINDINGS = false;
    static constexpr bool USE_MEMORY_MAPS_FOR_UPLOADS = true;
};

using BufferCache = VideoCommon::BufferCache<BufferCacheParams>;

} // namespace Vulkan
