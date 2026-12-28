// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <optional>
#include <source_location>
#include <string_view>
#include <unordered_set>
#include <vector>

#include <boost/container/static_vector.hpp>

#include "common/common_types.h"
#include "common/dkb_cpu_trace.h"
#include "common/dkb_frame_trace.h"
#include "common/unique_function.h"
#include "video_core/control/channel_state_cache.h"
#include "video_core/engines/maxwell_dma.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/nx2_debug_control.h"
#include "video_core/ocarina_camera.h"
#include "video_core/ocarina_upscale.h"
#include "video_core/oot_network.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/renderer_vulkan/blit_image.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_descriptor_buffer.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_fence_manager.h"
#include "video_core/renderer_vulkan/vk_frame_dump.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/renderer_vulkan/vk_query_cache.h"
#include "video_core/renderer_vulkan/vk_render_pass_cache.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/vertex_input_cache.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Core {
class System;
}

namespace Core::Frontend {
class EmuWindow;
}

namespace Tegra {

namespace Engines {
class Maxwell3D;
}

} // namespace Tegra

namespace Vulkan {

struct FramebufferTextureInfo;

class StateTracker;
class RasterizerVulkan;

struct DrawParams {
    u32 base_instance;
    u32 num_instances;
    u32 base_vertex;
    u32 num_vertices;
    u32 first_index;
    bool is_indexed;
};

class AccelerateDMA : public Tegra::Engines::AccelerateDMAInterface {
public:
    explicit AccelerateDMA(BufferCache& buffer_cache, TextureCache& texture_cache,
                           Scheduler& scheduler, RasterizerVulkan& rasterizer);

    bool BufferCopy(GPUVAddr start_address, GPUVAddr end_address, u64 amount) override;

    bool BufferClear(GPUVAddr src_address, u64 amount, u32 value) override;

    bool ImageToBuffer(const Tegra::DMA::ImageCopy& copy_info, const Tegra::DMA::ImageOperand& src,
                       const Tegra::DMA::BufferOperand& dst) override;

    bool BufferToImage(const Tegra::DMA::ImageCopy& copy_info, const Tegra::DMA::BufferOperand& src,
                       const Tegra::DMA::ImageOperand& dst) override;

private:
    template <bool IS_IMAGE_UPLOAD>
    bool DmaBufferImageCopy(const Tegra::DMA::ImageCopy& copy_info,
                            const Tegra::DMA::BufferOperand& src,
                            const Tegra::DMA::ImageOperand& dst);

    BufferCache& buffer_cache;
    TextureCache& texture_cache;
    Scheduler& scheduler;
    RasterizerVulkan& rasterizer;
};

class RasterizerVulkan final : public VideoCore::RasterizerInterface,
                               protected VideoCommon::ChannelSetupCaches<VideoCommon::ChannelInfo> {
    friend class AccelerateDMA;
public:
    explicit RasterizerVulkan(Core::Frontend::EmuWindow& emu_window_, Tegra::GPU& gpu_,
                              Tegra::MaxwellDeviceMemoryManager& device_memory_,
                              const Device& device_, MemoryAllocator& memory_allocator_,
                              StateTracker& state_tracker_, Scheduler& scheduler_);
    ~RasterizerVulkan() override;

    void Draw(bool is_indexed, u32 instance_count) override;

    /// EDEN_NX2_RENDER_UNLEND: a draw the back posts unlent, which GPURender records.
    struct UnlentDraw;
    /// EDEN_NX2_RENDER_UNLEND_CLEAR: a clear the back posts unlent, which GPURender records.
    struct UnlentClear;
    /// EDEN_NX2_RENDER_UNLEND_DISPATCH: a dispatch the back posts unlent, which GPURender records.
    struct UnlentDispatch;
    void DrawIndirect() override;
    void DrawTexture() override;
    void Clear(u32 layer_count) override;
    void DispatchCompute() override;
    void ResetCounter(VideoCommon::QueryType type) override;
    void Query(GPUVAddr gpu_addr, VideoCommon::QueryType type,
               VideoCommon::QueryPropertiesFlags flags, u32 payload, u32 subreport) override;
    void BindGraphicsUniformBuffer(size_t stage, u32 index, GPUVAddr gpu_addr, u32 size) override;
    void DisableGraphicsUniformBuffer(size_t stage, u32 index) override;
    void FlushAll() override;
    void FlushRegion(DAddr addr, u64 size,
                     VideoCommon::CacheType which = VideoCommon::CacheType::All) override;
    void FlushRegionForRead(DAddr addr, u64 size) override;
    void FinishRead(DAddr addr, u64 size) override;
    bool NoteReportPending(DAddr addr, u64 size) override;
    void FinishReport(DAddr addr, u64 size) override;
    GpuWrittenList ReadGpuWrittenCommandList(DAddr addr, std::span<u8> out, bool past_sync,
                                             u64* pending_tick = nullptr) override;
    bool IsGpuTickDone(u64 tick) override;
    void NoteGpuWrittenCommandListSynced(DAddr page) override;
    void FlushGpuWrittenCommandListPages(std::span<const DAddr> pages) override;
    bool Nx2ListSlotsSupported() const override;
    std::optional<u32> Nx2AcquireListSlot() override;
    void Nx2ReleaseListSlot(u32 slot) override;
    void Nx2SnapshotListWords(DAddr device_addr, u32 count, u32 slot) override;
    void Nx2NoteOwedListWord(DAddr device_addr, u32 value) override;
    void Nx2NoteInlineQmdGrid(DAddr device_addr, u32 x, u32 y, u32 z) override;
    void Nx2ReadListSlots(std::span<const u32> slots, std::span<u32> words) override;
    void Nx2CheckListSlot(u32 slot, std::span<const u32> words) override;
    bool MustFlushRegion(DAddr addr, u64 size,
                         VideoCommon::CacheType which = VideoCommon::CacheType::All) override;
    VideoCore::RasterizerDownloadArea GetFlushArea(DAddr addr, u64 size) override;
    bool HasPendingQueries(DAddr addr, u64 size) override;
    bool HoldsQueries(DAddr addr, u64 size) override;
    bool MayHoldImagesOrReports(DAddr addr, u64 size) override;
    void InvalidateRegion(DAddr addr, u64 size,
                          VideoCommon::CacheType which = VideoCommon::CacheType::All) override;
    void PrepareRegionWrite(DAddr addr, u64 size, VideoCommon::CacheType which) override;
    void DiscardPendingBufferDownloads(DAddr cpu_addr, u64 size) override;
    void InnerInvalidation(std::span<const std::pair<DAddr, std::size_t>> sequences) override;
    void InvalidateConstantBufferData(
        std::span<const std::pair<DAddr, std::size_t>> sequences) override;
    [[nodiscard]] u64 ConstantBufferFilterEpoch() const noexcept override;
    [[nodiscard]] bool ConstantBufferRangeCleanOfCaches(DAddr device_addr,
                                                        u64 size) const override;
    void OnCacheInvalidation(DAddr addr, u64 size) override;
    void OnCacheInvalidations(std::span<const std::pair<DAddr, u64>> ranges) override;
    bool TryCacheInvalidation(DAddr addr, u64 size) override;
    bool OnCPUWrite(DAddr addr, u64 size) override;
    void InvalidateGPUCache() override;
    void UnmapMemory(DAddr addr, u64 size) override;
    void ModifyGPUMemory(size_t as_id, GPUVAddr addr, u64 size) override;
    void SignalFence(std::function<void()>&& func) override;
    void SyncOperation(std::function<void()>&& func) override;
    void SignalSyncPoint(u32 value) override;
    void SignalReference() override;
    void ReleaseFences(bool force = true) override;
    void FlushQueryResults(DAddr addr, u64 size) override;
    void FlushAndInvalidateRegion(
        DAddr addr, u64 size, VideoCommon::CacheType which = VideoCommon::CacheType::All) override;
    void WaitForIdle() override;
    void FragmentBarrier() override;
    void TiledCacheBarrier() override;
    void FlushCommands() override;
    void TickFrame() override;
    bool AccelerateConditionalRendering() override;
    bool HasDrawTransformFeedback() override;
    bool AccelerateSurfaceCopy(const Tegra::Engines::Fermi2D::Surface& src,
                               const Tegra::Engines::Fermi2D::Surface& dst,
                               const Tegra::Engines::Fermi2D::Config& copy_config) override;
    bool SupportsGameDlssNetwork() const override;
    bool UsesNvidiaDlss() const override;
    bool CanProbeGameDlssOutput() const override {
        return true;
    }
    std::optional<VideoCore::GameDlssProbe> ProbeGameDlssOutput(
        const Tegra::Engines::Fermi2D::Surface& src, const Tegra::Engines::Fermi2D::Surface& dst,
        std::optional<std::array<u32, 2>> src_region) override;
    bool AccelerateTemporalUpscale(const Tegra::Engines::Fermi2D::Surface& src,
                                   const Tegra::Engines::Fermi2D::Surface& dst,
                                   const Tegra::Engines::Fermi2D::Surface& motion_vectors,
                                   const Tegra::Texture::TICEntry* depth,
                                   std::array<f32, 2> jitter,
                                   std::array<f32, 2> motion_scale, bool use_history,
                                   std::optional<std::array<u32, 2>> render_region,
                                   bool depth_from_draws,
                                   std::array<u32, 2> output_region) override;
    std::optional<DuskDrawTargets> TakeDuskDrawTargets() override;
    /// The game's motion vectors and depth kept for frame generation.
    [[nodiscard]] const FrameGenGameInputs& FrameGenInputs() const noexcept {
        return texture_cache_runtime.frame_gen_inputs;
    }
    void DropDuskDrawTargets() override;
    VideoCommon::OotNetwork::BypassState* OotNetworkBypass() override;
    Tegra::Engines::AccelerateDMAInterface& AccessAccelerateDMA() override;
    void AccelerateInlineToMemory(GPUVAddr address, size_t copy_size,
                                  std::span<const u8> memory) override;
    void LoadDiskResources(u64 title_id, std::stop_token stop_loading,
                           const VideoCore::DiskResourceLoadCallback& callback) override;

    void InitializeChannel(Tegra::Control::ChannelState& channel) override;

    void BindChannel(Tegra::Control::ChannelState& channel) override;

    void ReleaseChannel(s32 channel_id) override;
    std::optional<FramebufferTextureInfo> AccelerateDisplay(const Tegra::FramebufferConfig& config,
                                                            VAddr framebuffer_addr,
                                                            u32 pixel_stride);

private:
    static constexpr const u64 NEEDS_D24[] = {
        0x01006A800016E000ULL, // SSBU
        0x0100E95004038000ULL, // XC2
        0x0100A6301214E000ULL, // FE:Engage
    };
    static constexpr size_t MAX_TEXTURES = 192;
    static constexpr size_t MAX_IMAGES = 48;
    static constexpr size_t MAX_IMAGE_VIEWS = MAX_TEXTURES + MAX_IMAGES;

    static constexpr VkDeviceSize DEFAULT_BUFFER_SIZE = 4 * sizeof(float);

    template <typename Func>
    void PrepareDraw(bool is_indexed, Func&&, bool is_indirect = false,
                     std::optional<u32> direct_instances = std::nullopt);

    void CaptureIndirectTrace();
    void CollectIndirectTrace();
    void TraceDrawFailure(std::string_view reason);
    /// Remembers render target 0 of a draw that can hold Ocarina of Time's tonemapped image.
    void TrackOotTonemappedImage();
    bool TryNx2IndirectReset(bool is_indexed, u32 instance_count);
    /// The Duskbloods: remembers the draw's velocity target and its depth (TakeDuskDrawTargets).
    void TrackDuskDrawTargets();

    /// EDEN_NX2_RENDER_UNLEND, on the back: resolves the pipeline and the buffer half of a warm
    /// direct draw and posts the rest to GPURender. False when the draw has to be lent instead.
    bool TryUnlendDraw(bool is_indexed, u32 instance_count);
    /// EDEN_NX2_RENDER_UNLEND_CLEAR, on the back: posts a clear to GPURender. False when it has
    /// to be lent instead.
    bool TryUnlendClear(u32 layer_count);
    /// GPURender: records an unlent clear from its view of the channel's registers.
    void PlayUnlentClear(UnlentClear& clear);
    /// EDEN_NX2_RENDER_UNLEND_DISPATCH, on the back: resolves a dispatch's pipeline and buffer
    /// half and posts the rest to GPURender. False when it has to be lent instead.
    bool TryUnlendDispatch();
    /// GPURender: records an unlent dispatch.
    void PlayUnlentDispatch(UnlentDispatch& dispatch);
    /// The clear itself, from the engine's registers or GPURender's view of them.
    void ClearImpl(Tegra::Engines::Maxwell3D::Regs& regs, u32 layer_count);
    /// The back: posts `op` to GPURender with the state tracker on the view's flags (its submits
    /// invalidate those, LendEnter hands them to the engine). False when `kind` is not posted.
    template <typename Op>
    bool PostRenderOp(VideoCommon::GpuSplit::PostedOp kind, Op&& op);
    /// EDEN_NX2_RENDER_POST_FENCE: posts a clean immediate fence (`op` makes it on GPURender),
    /// the closing gather run here first. False when it has to be lent.
    template <typename Op>
    bool PostFence(Op&& op);
    /// Whether a fence of the kind can be posted now (counts why not).
    bool FencePostable(VideoCommon::GpuSplit::PostedOp kind);
    template <typename Op>
    void PostCheckedFence(VideoCommon::GpuSplit::PostedOp kind, Op&& op);
    /// The back: a report since the last lent fence owes the query sync (PostFence).
    bool fence_query_owed{};
    /// The back (EDEN_NX2_RENDER_PAYLOAD_E): the host syncs of the payload releases it wrote, in
    /// stream order, until a lent call hands them to the query cache (LendEnter).
    struct PayloadSync {
        DAddr address;
        u64 value;
        u64 size;
    };
    std::vector<PayloadSync> back_payload_sync;
    /// What QueryCacheRuntime::SyncValues records for the values (the buffers' own uploads, then
    /// the copies), through the buffer arena: the back collects it, GPURender in a lent call
    /// records it.
    void RecordPayloadSyncs(std::span<const PayloadSync> syncs);
    /// EDEN_NX2_RENDER_QUERY_SYNC_E (the back): a report since the last lent sync whose value
    /// GPURender syncs where the back named no buffer for it (a lent report).
    bool query_sync_lent_only{};
    /// The back: the device addresses of the Z-pass reports it posted since the last sync.
    std::vector<DAddr> samples_slots;
    /// The value syncs of a posted fence or wait for idle, collected by the back at its place.
    struct QuerySyncPacket {
        VideoCommon::CommandArena commands;
        u64 stamp{};
        std::vector<QuerySyncTarget> targets;
    };
    void CollectQuerySync(QuerySyncPacket& packet);
    /// The back: whether a sync made now has to be lent for its query values.
    [[nodiscard]] bool QuerySyncOwed() const;
    /// The back, lending a fence: GPURender syncs everything pending there.
    void NoteSyncLent();
    /// EDEN_NX2_RENDER_POST_FENCE_REPORT: posts a fence-flagged payload report as a fence, its
    /// value's host sync before it. False when it has to be lent.
    bool PostFenceReport(GPUVAddr gpu_addr, VideoCommon::QueryPropertiesFlags flags, u32 payload,
                         u32 subreport);
    /// GPURender, playing a posted fence: the back ran its closing gather.
    bool posted_fence_playing{};
    /// GPURender: records an unlent draw from its view of the channel's registers.
    void PlayUnlentDraw(UnlentDraw& draw);
    /// Around each lent call (GpuSplit::SetLendHooks): the engine takes the flags GPURender's
    /// view holds, and the view takes the engine's after the call; the buffer commands the call
    /// queued play before it returns.
    static void* LendEnter(void* rasterizer);
    static void LendLeave(void* rasterizer, void* engine);
    /// The registers GPURender's dynamic state reads: its view while it plays an unlent draw.
    [[nodiscard]] Tegra::Engines::Maxwell3D& DrawEngine() noexcept {
        return render_engine != nullptr ? *render_engine : *maxwell3d;
    }
    /// What a draw leaves for Ocarina of Time's upscalers once recorded.
    void NoteOcarinaDraw(const GraphicsPipeline& pipeline);
    void MarkOcarinaEffectsIfAlive();

    void FlushWork(bool ends_pass = false);
    void FlushDeferredQueryWfi();

    void TraceRenderState(bool is_indexed, const char* outcome, const Framebuffer* framebuffer);
    [[nodiscard]] bool DebugSkipsDraw(u32 index, const GraphicsPipeline& pipeline) const;
    void RecordDebugDraw(u32 index, bool is_indexed, bool is_indirect, bool skipped,
                         const GraphicsPipeline& pipeline);

    /// Records the copies of the command list pages the work just recorded wrote and submits, so
    /// the GPU makes them now (BufferCache::Nx2CopyListPages).
    void SubmitNx2ListCopies();

    /// Records the dynamic state of the draw being prepared with `pipeline` (null for
    /// DrawTexture's blit).
    void UpdateDynamicStates(const GraphicsPipeline* pipeline);

    using DynamicCommands = std::vector<Common::UniqueFunction<void, const vk::CommandBuffer&>>;
    DynamicCommands* dynamic_commands{};

    template <typename F>
    void RecordDynamic(F&& command,
                       std::source_location location = std::source_location::current());

    void HandleTransformFeedback();

    void UpdateViewportsState(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateScissorsState(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateDepthBias(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateBlendConstants(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateDepthBounds(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateStencilFaces(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateLineWidth(Tegra::Engines::Maxwell3D::Regs& regs);

    void UpdateCullMode(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateDepthBoundsTestEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateDepthTestEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateDepthWriteEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateDepthCompareOp(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdatePrimitiveRestartEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateRasterizerDiscardEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateConservativeRasterizationMode(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateLineStippleEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateLineStipple(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateLineRasterizationMode(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateDepthBiasEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateLogicOpEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateDepthClampEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateAlphaToCoverageEnable(Tegra::Engines::Maxwell3D::Regs& regs,
                                     const GraphicsPipeline* pipeline);
    void UpdateAlphaToOneEnable(Tegra::Engines::Maxwell3D::Regs& regs,
                                const GraphicsPipeline* pipeline);
    void UpdateFrontFace(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateStencilOp(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateStencilTestEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateLogicOp(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateBlending(Tegra::Engines::Maxwell3D::Regs& regs, const GraphicsPipeline* pipeline);
    void UpdateColorWriteEnable(Tegra::Engines::Maxwell3D::Regs& regs);

    void UpdateVertexInput(Tegra::Engines::Maxwell3D::Regs& regs);
    [[nodiscard]] VideoCommon::VertexInputKey VertexInputKeyOf(
        const Tegra::Engines::Maxwell3D::Regs& regs, u32 max_attributes, u32 max_bindings) const;

    /// A dynamic vertex input state: what vkCmdSetVertexInputEXT is given.
    struct VertexInputState {
        boost::container::static_vector<VkVertexInputBindingDescription2EXT, 32> bindings;
        boost::container::static_vector<VkVertexInputAttributeDescription2EXT, 32> attributes;
    };
    /// Builds the state from the attribute formats, vertex streams and repacked bindings (the
    /// registers VideoCommon::VertexInputKey holds).
    void BuildVertexInput(const Tegra::Engines::Maxwell3D::Regs& regs, u32 max_attributes,
                          u32 max_bindings, VertexInputState& state);
    /// Dynamic vertex input states built before, by the registers they were built from.
    VideoCommon::VertexInputCache<VertexInputState> vertex_input_cache;
    /// The vertex stream strides the vertex input was last recorded with, and the streams its
    /// attributes read: without extended dynamic state only the vertex input gives the host the
    /// strides (UpdateVertexInput).
    std::array<u32, VideoCommon::VertexInputKey::MaxEntries> input_strides{};
    u32 input_stride_streams{};

    /// Monotonic storage + fast direct-mapped lookup for dynamic vertex input states (raw stable
    /// pointers avoid shared_ptr atomic refcount churn on GPUBack and VulkanWorker).
    struct FastViEntry {
        VideoCommon::VertexInputKey key{};
        u64 hash{};
        const VertexInputState* state{};
    };
    std::deque<VertexInputState> vertex_input_storage;
    std::array<FastViEntry, 1024> fast_vi_table{};
    ::Common::unordered_map<
        u64, boost::container::small_vector<std::pair<VideoCommon::VertexInputKey, const VertexInputState*>, 2>>
        fast_vi_map;
    const VertexInputState* bound_vertex_input{};
    u64 bound_vertex_input_epoch{~u64{0}};
    u32 bound_vi_max_bindings{};
    u32 bound_vi_repacked_mask{};
    std::array<u32, 32> bound_vi_strides{};
    VideoCommon::VertexInputKey cached_vi_key{};
    bool cached_vi_key_valid{};
    u32 cached_vi_stride_dirty_mask{};

    /// Coalesced scalar dynamic state packet recorded as one trivially-destructible Scheduler chunk.
    struct DynamicScalarPacket {
        enum BitIndex : u32 {
            DepthBiasIdx = 0,
            BlendConstantsIdx = 1,
            DepthBoundsIdx = 2,
            LineWidthIdx = 3,
            CullModeIdx = 4,
            DepthCompareOpIdx = 5,
            FrontFaceIdx = 6,
            StencilOpIdx = 7,
            DepthBoundsTestEnableIdx = 8,
            DepthTestEnableIdx = 9,
            DepthWriteEnableIdx = 10,
            StencilTestEnableIdx = 11,
            PrimitiveTopologyIdx = 12,
            PrimitiveRestartEnableIdx = 13,
            RasterizerDiscardEnableIdx = 14,
            DepthBiasEnableIdx = 15,
            LogicOpIdx = 16,
            LogicOpEnableIdx = 17,
            DepthClampEnableIdx = 18,
            LineRasterModeIdx = 19,
            LineStippleEnableIdx = 20,
            ConservativeRasterModeIdx = 21,
            AlphaToCoverageEnableIdx = 22,
            AlphaToOneEnableIdx = 23,
            StencilReferenceIdx = 24,
            StencilWriteMaskIdx = 25,
            StencilCompareMaskIdx = 26,
        };
        enum Bit : u32 {
            DepthBias = 1U << DepthBiasIdx,
            BlendConstants = 1U << BlendConstantsIdx,
            DepthBounds = 1U << DepthBoundsIdx,
            LineWidth = 1U << LineWidthIdx,
            CullMode = 1U << CullModeIdx,
            DepthCompareOp = 1U << DepthCompareOpIdx,
            FrontFace = 1U << FrontFaceIdx,
            StencilOp = 1U << StencilOpIdx,
            DepthBoundsTestEnable = 1U << DepthBoundsTestEnableIdx,
            DepthTestEnable = 1U << DepthTestEnableIdx,
            DepthWriteEnable = 1U << DepthWriteEnableIdx,
            StencilTestEnable = 1U << StencilTestEnableIdx,
            PrimitiveTopology = 1U << PrimitiveTopologyIdx,
            PrimitiveRestartEnable = 1U << PrimitiveRestartEnableIdx,
            RasterizerDiscardEnable = 1U << RasterizerDiscardEnableIdx,
            DepthBiasEnable = 1U << DepthBiasEnableIdx,
            LogicOp = 1U << LogicOpIdx,
            LogicOpEnable = 1U << LogicOpEnableIdx,
            DepthClampEnable = 1U << DepthClampEnableIdx,
            LineRasterMode = 1U << LineRasterModeIdx,
            LineStippleEnable = 1U << LineStippleEnableIdx,
            ConservativeRasterMode = 1U << ConservativeRasterModeIdx,
            AlphaToCoverageEnable = 1U << AlphaToCoverageEnableIdx,
            AlphaToOneEnable = 1U << AlphaToOneEnableIdx,
            StencilReference = 1U << StencilReferenceIdx,
            StencilWriteMask = 1U << StencilWriteMaskIdx,
            StencilCompareMask = 1U << StencilCompareMaskIdx,
        };

        static constexpr u32 ENABLES_ONLY_MASK =
            DepthBoundsTestEnable | DepthTestEnable | DepthWriteEnable | StencilTestEnable |
            PrimitiveRestartEnable | RasterizerDiscardEnable | DepthBiasEnable | LogicOpEnable |
            DepthClampEnable | LineStippleEnable | AlphaToCoverageEnable | AlphaToOneEnable;
        static constexpr u32 COMPACT_NO_STENCIL_MASK =
            ENABLES_ONLY_MASK | CullMode | DepthCompareOp | FrontFace | PrimitiveTopology;
        static constexpr u32 COMPACT_MASK =
            COMPACT_NO_STENCIL_MASK | StencilReference | StencilWriteMask | StencilCompareMask;
        static constexpr u32 COMPACT_DEPTH_BIAS_MASK = COMPACT_NO_STENCIL_MASK | DepthBias;
        static constexpr u32 COMPACT_DEPTH_BIAS_STENCIL_MASK = COMPACT_MASK | DepthBias;
        static constexpr u32 COMPACT_STENCIL_FULL_MASK = COMPACT_MASK | StencilOp;

        u32 mask{};
        u32 enables{};
        f32 depth_bias_constant{};
        f32 depth_bias_clamp{};
        f32 depth_bias_slope{};
        std::array<f32, 4> blend_constants{};
        f32 depth_bounds_min{};
        f32 depth_bounds_max{};
        f32 line_width{};
        u32 stencil_ref_front{};
        u32 stencil_ref_back{};
        u32 stencil_write_mask_front{};
        u32 stencil_write_mask_back{};
        u32 stencil_compare_mask_front{};
        u32 stencil_compare_mask_back{};
        u8 cull_mode{};
        u8 depth_compare_op{};
        u8 front_face{};
        u8 primitive_topology{};
        u8 logic_op{};
        u8 line_raster_mode{};
        u8 conservative_raster_mode{};
        u8 stencil_two_sided{};
        u8 stencil_front_fail{};
        u8 stencil_front_pass{};
        u8 stencil_front_depth_fail{};
        u8 stencil_front_compare{};
        u8 stencil_back_fail{};
        u8 stencil_back_pass{};
        u8 stencil_back_depth_fail{};
        u8 stencil_back_compare{};
    };
    static_assert(std::is_trivially_destructible_v<DynamicScalarPacket>);
    static_assert(sizeof(DynamicScalarPacket) <= 96);

    struct CompactEnablesPacket {
        u32 mask;
        u32 enables;

        static void ExecuteEnables(vk::CommandBuffer cmdbuf, u32 m, u32 e) {
            for (; m != 0; m &= m - 1) {
                switch (static_cast<DynamicScalarPacket::BitIndex>(std::countr_zero(m))) {
                case DynamicScalarPacket::DepthBoundsTestEnableIdx:
                    cmdbuf.SetDepthBoundsTestEnableEXT(
                        (e & DynamicScalarPacket::DepthBoundsTestEnable) != 0);
                    break;
                case DynamicScalarPacket::DepthTestEnableIdx:
                    cmdbuf.SetDepthTestEnableEXT((e & DynamicScalarPacket::DepthTestEnable) != 0);
                    break;
                case DynamicScalarPacket::DepthWriteEnableIdx:
                    cmdbuf.SetDepthWriteEnableEXT((e & DynamicScalarPacket::DepthWriteEnable) != 0);
                    break;
                case DynamicScalarPacket::StencilTestEnableIdx:
                    cmdbuf.SetStencilTestEnableEXT((e & DynamicScalarPacket::StencilTestEnable) !=
                                                   0);
                    break;
                case DynamicScalarPacket::PrimitiveRestartEnableIdx:
                    cmdbuf.SetPrimitiveRestartEnableEXT(
                        (e & DynamicScalarPacket::PrimitiveRestartEnable) != 0);
                    break;
                case DynamicScalarPacket::RasterizerDiscardEnableIdx:
                    cmdbuf.SetRasterizerDiscardEnableEXT(
                        (e & DynamicScalarPacket::RasterizerDiscardEnable) != 0);
                    break;
                case DynamicScalarPacket::DepthBiasEnableIdx:
                    cmdbuf.SetDepthBiasEnableEXT((e & DynamicScalarPacket::DepthBiasEnable) != 0);
                    break;
                case DynamicScalarPacket::LogicOpEnableIdx:
                    cmdbuf.SetLogicOpEnableEXT((e & DynamicScalarPacket::LogicOpEnable) != 0);
                    break;
                case DynamicScalarPacket::DepthClampEnableIdx:
                    cmdbuf.SetDepthClampEnableEXT((e & DynamicScalarPacket::DepthClampEnable) != 0);
                    break;
                case DynamicScalarPacket::LineStippleEnableIdx:
                    cmdbuf.SetLineStippleEnableEXT((e & DynamicScalarPacket::LineStippleEnable) !=
                                                   0);
                    break;
                case DynamicScalarPacket::AlphaToCoverageEnableIdx:
                    cmdbuf.SetAlphaToCoverageEnableEXT(
                        (e & DynamicScalarPacket::AlphaToCoverageEnable) != 0 ? VK_TRUE : VK_FALSE);
                    break;
                case DynamicScalarPacket::AlphaToOneEnableIdx:
                    cmdbuf.SetAlphaToOneEnableEXT(
                        (e & DynamicScalarPacket::AlphaToOneEnable) != 0 ? VK_TRUE : VK_FALSE);
                    break;
                default:
                    break;
                }
            }
        }

        void operator()(vk::CommandBuffer cmdbuf) const {
            ExecuteEnables(cmdbuf, mask, enables);
        }
    };
    struct CompactBasicPacket {
        u32 mask;
        u32 enables;
        u8 cull_mode;
        u8 depth_compare_op;
        u8 front_face;
        u8 primitive_topology;

        void ExecuteBasic(vk::CommandBuffer cmdbuf) const {
            if (const u32 enable_bits = mask & DynamicScalarPacket::ENABLES_ONLY_MASK;
                enable_bits != 0) {
                CompactEnablesPacket::ExecuteEnables(cmdbuf, enable_bits, enables);
            }
            constexpr u32 BASIC_ENUMS_MASK =
                DynamicScalarPacket::CullMode | DynamicScalarPacket::DepthCompareOp |
                DynamicScalarPacket::FrontFace | DynamicScalarPacket::PrimitiveTopology;
            const u32 enum_bits = mask & BASIC_ENUMS_MASK;
            if (enum_bits == 0) {
                return;
            }
            if ((enum_bits & DynamicScalarPacket::CullMode) != 0) {
                cmdbuf.SetCullModeEXT(static_cast<VkCullModeFlags>(cull_mode));
            }
            if ((enum_bits & DynamicScalarPacket::DepthCompareOp) != 0) {
                cmdbuf.SetDepthCompareOpEXT(static_cast<VkCompareOp>(depth_compare_op));
            }
            if ((enum_bits & DynamicScalarPacket::FrontFace) != 0) {
                cmdbuf.SetFrontFaceEXT(static_cast<VkFrontFace>(front_face));
            }
            if ((enum_bits & DynamicScalarPacket::PrimitiveTopology) != 0) {
                cmdbuf.SetPrimitiveTopologyEXT(
                    static_cast<VkPrimitiveTopology>(primitive_topology));
            }
        }

        void operator()(vk::CommandBuffer cmdbuf) const {
            ExecuteBasic(cmdbuf);
        }
    };
    struct CompactStencilPacket {
        CompactBasicPacket basic;
        u32 stencil_ref_front;
        u32 stencil_ref_back;
        u32 stencil_write_mask_front;
        u32 stencil_write_mask_back;
        u32 stencil_compare_mask_front;
        u32 stencil_compare_mask_back;

        void ExecuteStencilMasks(vk::CommandBuffer cmdbuf) const {
            const u32 mask = basic.mask;
            if ((mask & DynamicScalarPacket::StencilReference) != 0) {
                const bool set_back = stencil_ref_front != stencil_ref_back;
                cmdbuf.SetStencilReference(
                    set_back ? VK_STENCIL_FACE_FRONT_BIT : VK_STENCIL_FACE_FRONT_AND_BACK,
                    stencil_ref_front);
                if (set_back) {
                    cmdbuf.SetStencilReference(VK_STENCIL_FACE_BACK_BIT, stencil_ref_back);
                }
            }
            if ((mask & DynamicScalarPacket::StencilWriteMask) != 0) {
                const bool set_back = stencil_write_mask_front != stencil_write_mask_back;
                cmdbuf.SetStencilWriteMask(
                    set_back ? VK_STENCIL_FACE_FRONT_BIT : VK_STENCIL_FACE_FRONT_AND_BACK,
                    stencil_write_mask_front);
                if (set_back) {
                    cmdbuf.SetStencilWriteMask(VK_STENCIL_FACE_BACK_BIT, stencil_write_mask_back);
                }
            }
            if ((mask & DynamicScalarPacket::StencilCompareMask) != 0) {
                const bool set_back = stencil_compare_mask_front != stencil_compare_mask_back;
                cmdbuf.SetStencilCompareMask(
                    set_back ? VK_STENCIL_FACE_FRONT_BIT : VK_STENCIL_FACE_FRONT_AND_BACK,
                    stencil_compare_mask_front);
                if (set_back) {
                    cmdbuf.SetStencilCompareMask(VK_STENCIL_FACE_BACK_BIT,
                                                 stencil_compare_mask_back);
                }
            }
        }

        void operator()(vk::CommandBuffer cmdbuf) const {
            basic.ExecuteBasic(cmdbuf);
            ExecuteStencilMasks(cmdbuf);
        }
    };
    struct CompactDepthBiasPacket {
        CompactBasicPacket basic;
        f32 depth_bias_constant;
        f32 depth_bias_clamp;
        f32 depth_bias_slope;
        bool depth_bias_ctrl;

        void ExecuteDepthBias(vk::CommandBuffer cmdbuf) const {
            if ((basic.mask & DynamicScalarPacket::DepthBias) != 0) {
                if (depth_bias_ctrl) {
                    static VkDepthBiasRepresentationInfoEXT bias_info{
                        .sType = VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT,
                        .pNext = nullptr,
                        .depthBiasRepresentation =
                            VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT,
                        .depthBiasExact = VK_FALSE,
                    };
                    cmdbuf.SetDepthBias(depth_bias_constant, depth_bias_clamp, depth_bias_slope,
                                        &bias_info);
                } else {
                    cmdbuf.SetDepthBias(depth_bias_constant, depth_bias_clamp, depth_bias_slope);
                }
            }
        }

        void operator()(vk::CommandBuffer cmdbuf) const {
            basic.ExecuteBasic(cmdbuf);
            ExecuteDepthBias(cmdbuf);
        }
    };
    struct CompactDepthBiasStencilPacket {
        CompactStencilPacket stencil;
        f32 depth_bias_constant;
        f32 depth_bias_clamp;
        f32 depth_bias_slope;
        bool depth_bias_ctrl;

        void operator()(vk::CommandBuffer cmdbuf) const {
            stencil(cmdbuf);
            if ((stencil.basic.mask & DynamicScalarPacket::DepthBias) != 0) {
                if (depth_bias_ctrl) {
                    static VkDepthBiasRepresentationInfoEXT bias_info{
                        .sType = VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT,
                        .pNext = nullptr,
                        .depthBiasRepresentation =
                            VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT,
                        .depthBiasExact = VK_FALSE,
                    };
                    cmdbuf.SetDepthBias(depth_bias_constant, depth_bias_clamp, depth_bias_slope,
                                        &bias_info);
                } else {
                    cmdbuf.SetDepthBias(depth_bias_constant, depth_bias_clamp, depth_bias_slope);
                }
            }
        }
    };
    struct CompactStencilFullPacket {
        CompactStencilPacket stencil;
        u8 front_fail;
        u8 front_pass;
        u8 front_depth_fail;
        u8 front_compare;
        u8 back_fail;
        u8 back_pass;
        u8 back_depth_fail;
        u8 back_compare;
        bool two_sided;

        void operator()(vk::CommandBuffer cmdbuf) const {
            stencil(cmdbuf);
            if ((stencil.basic.mask & DynamicScalarPacket::StencilOp) != 0) {
                if (two_sided) {
                    cmdbuf.SetStencilOpEXT(VK_STENCIL_FACE_FRONT_BIT,
                                           static_cast<VkStencilOp>(front_fail),
                                           static_cast<VkStencilOp>(front_pass),
                                           static_cast<VkStencilOp>(front_depth_fail),
                                           static_cast<VkCompareOp>(front_compare));
                    cmdbuf.SetStencilOpEXT(VK_STENCIL_FACE_BACK_BIT,
                                           static_cast<VkStencilOp>(back_fail),
                                           static_cast<VkStencilOp>(back_pass),
                                           static_cast<VkStencilOp>(back_depth_fail),
                                           static_cast<VkCompareOp>(back_compare));
                } else {
                    cmdbuf.SetStencilOpEXT(VK_STENCIL_FACE_FRONT_AND_BACK,
                                           static_cast<VkStencilOp>(front_fail),
                                           static_cast<VkStencilOp>(front_pass),
                                           static_cast<VkStencilOp>(front_depth_fail),
                                           static_cast<VkCompareOp>(front_compare));
                }
            }
        }
    };
    static_assert(std::is_trivially_destructible_v<CompactEnablesPacket>);
    static_assert(std::is_trivially_destructible_v<CompactBasicPacket>);
    static_assert(std::is_trivially_destructible_v<CompactStencilPacket>);
    static_assert(std::is_trivially_destructible_v<CompactDepthBiasPacket>);
    static_assert(std::is_trivially_destructible_v<CompactDepthBiasStencilPacket>);
    static_assert(std::is_trivially_destructible_v<CompactStencilFullPacket>);

    /// Host-side value deduplication cache for Vulkan dynamic state within a RecordingEpoch.
    struct DynamicStateCache {
        enum Bit : u32 {
            Viewports = 1U << 0,
            Scissors = 1U << 1,
            DepthBias = 1U << 2,
            BlendConstants = 1U << 3,
            DepthBounds = 1U << 4,
            LineWidth = 1U << 5,
            CullMode = 1U << 6,
            FrontFace = 1U << 7,
            DepthCompareOp = 1U << 8,
            StencilOp = 1U << 9,
            DepthBoundsTestEnable = 1U << 10,
            DepthTestEnable = 1U << 11,
            DepthWriteEnable = 1U << 12,
            StencilTestEnable = 1U << 13,
            PrimitiveTopology = 1U << 14,
            PrimitiveRestartEnable = 1U << 15,
            RasterizerDiscardEnable = 1U << 16,
            DepthBiasEnable = 1U << 17,
            LogicOp = 1U << 18,
            LogicOpEnable = 1U << 19,
            DepthClampEnable = 1U << 20,
            LineRasterMode = 1U << 21,
            LineStippleEnable = 1U << 22,
            ConservativeRasterMode = 1U << 23,
            AlphaToCoverageEnable = 1U << 24,
            AlphaToOneEnable = 1U << 25,
            ColorWriteMask = 1U << 26,
            ColorBlendEnable = 1U << 27,
            ColorBlendEquation = 1U << 28,
            ColorWriteEnable = 1U << 29,
        };

        void SyncEpoch(u64 current_epoch) noexcept {
            if (epoch != current_epoch) {
                epoch = current_epoch;
                valid_mask = 0;
            }
        }
        void Invalidate() noexcept {
            epoch = ~u64{0};
            valid_mask = 0;
        }
        [[nodiscard]] bool CheckOrSetEnable(u32 bit, bool enable) noexcept {
            const bool valid = (valid_mask & bit) != 0;
            const bool prev = (enables & bit) != 0;
            if (valid && prev == enable) {
                return false;
            }
            valid_mask |= bit;
            if (enable) {
                enables |= bit;
            } else {
                enables &= ~bit;
            }
            return true;
        }

        u64 epoch{~u64{0}};
        u32 valid_mask{};
        u32 enables{};
        u32 num_viewports{};
        std::array<VkViewport, Maxwell::NumViewports> viewports{};
        u32 num_scissors{};
        std::array<VkRect2D, Maxwell::NumViewports> scissors{};
        f32 depth_bias_constant{};
        f32 depth_bias_clamp{};
        f32 depth_bias_slope{};
        std::array<f32, 4> blend_constants{};
        f32 depth_bounds_min{};
        f32 depth_bounds_max{};
        f32 line_width{};
        VkCullModeFlags cull_mode{};
        VkFrontFace front_face{};
        VkCompareOp depth_compare_op{};
        bool stencil_two_sided{};
        VkStencilOp stencil_front_fail{};
        VkStencilOp stencil_front_pass{};
        VkStencilOp stencil_front_depth_fail{};
        VkCompareOp stencil_front_compare{};
        VkStencilOp stencil_back_fail{};
        VkStencilOp stencil_back_pass{};
        VkStencilOp stencil_back_depth_fail{};
        VkCompareOp stencil_back_compare{};
        VkPrimitiveTopology primitive_topology{};
        VkLogicOp logic_op{};
        VkLineRasterizationModeEXT line_raster_mode{};
        VkConservativeRasterizationModeEXT conservative_raster_mode{};
        std::array<VkColorComponentFlags, Maxwell::NumRenderTargets> color_write_masks{};
        std::array<VkBool32, Maxwell::NumRenderTargets> color_blend_enables{};
        std::array<VkColorBlendEquationEXT, Maxwell::NumRenderTargets> color_blend_equations{};
        std::array<VkBool32, Maxwell::NumRenderTargets> color_write_enables{};
    };
    struct ViewportScissorEnv {
        u32 window_origin_mode{};
        u32 vp_scale_offset_enabled{};
        u32 clip_x{};
        u32 clip_width{};
        u32 clip_y{};
        u32 clip_height{};

        [[nodiscard]] bool operator==(const ViewportScissorEnv&) const noexcept = default;
    };
    struct PendingViewportScissor {
        VkViewport viewport;
        VkRect2D scissor;
        u32 viewport_slot;
        u32 scissor_slot;
        bool has_viewport;
        bool has_scissor;
    };
    struct PendingDrawState {
        enum class ScalarKind : u8 {
            None = 0,
            Enables = 1,
            Basic = 2,
            DepthBias = 3,
            Stencil = 4,
            DepthBiasStencil = 5,
            StencilFull = 6,
        };

        u64 epoch;
        PendingViewportScissor vp_sc;
        const VertexInputState* vertex_input;
        union ScalarUnion {
            CompactEnablesPacket enables;
            CompactBasicPacket basic;
            CompactDepthBiasPacket depth_bias;
            CompactStencilPacket stencil;
            CompactDepthBiasStencilPacket depth_bias_stencil;
            CompactStencilFullPacket stencil_full;
        } scalar;
        ScalarKind scalar_kind;
        u8 color_write_enable_mask;
        bool has_color_write_enable;
        bool has_depth_bounds;
        f32 depth_bounds_min;
        f32 depth_bounds_max;

        [[nodiscard]] bool HasAny() const noexcept {
            return vp_sc.has_viewport || vp_sc.has_scissor || scalar_kind != ScalarKind::None ||
                   has_color_write_enable || has_depth_bounds || vertex_input != nullptr;
        }
        [[nodiscard]] explicit operator bool() const noexcept {
            return HasAny();
        }
    };
    static_assert(std::is_trivially_destructible_v<PendingDrawState>);

    ViewportScissorEnv last_vp_sc_env{};
    bool vp_sc_env_valid{};
    Maxwell::DepthMode last_vp_depth_mode{};
    bool last_vp_is_rescaling{};
    bool last_sc_is_rescaling{};
    PendingViewportScissor* active_vp_sc_packet{};
    DynamicStateCache dyn_cache{};
    DynamicScalarPacket* active_scalar_packet{};
    PendingDrawState pending_draw_state{};
    PendingDrawState* active_draw_state{};
    GraphicsPipeline::PendingDescriptorBind pending_descriptor_bind{};
    Vulkan::PendingIndexBind pending_index_bind{};
    static void ExecutePendingDrawState(vk::CommandBuffer cmdbuf, const PendingDrawState& state);
    static void RecordDirectDraw(Scheduler& scheduler, DrawParams params,
                                 std::pair<u64, u64> hashes,
                                 GraphicsPipeline::PendingDescriptorBind pending_bind = {},
                                 Vulkan::PendingIndexBind pending_index = {},
                                 PendingDrawState pending_state = {},
                                 std::source_location location = std::source_location::current());
    void FlushPendingDescriptorBind();
    /// Cached stride-69 stream bitmask to skip VertexRepackMask scans when no stream has stride 69.
    const Tegra::Engines::Maxwell3D* last_repack_maxwell3d{};
    s32 last_repack_channel_id = -1;
    bool last_repack_dynamic_input{};
    u32 stride69_streams_mask{};
    Tegra::Engines::Maxwell3D::DirtyState::Flags dynamic_state_mask{};
    Tegra::Engines::Maxwell3D::DirtyState::Flags vertex_input_clear_mask{};
    Tegra::Engines::Maxwell3D::DirtyState::Flags viewport_clear_mask{};
    Tegra::Engines::Maxwell3D::DirtyState::Flags scissor_clear_mask{};
    std::atomic<u64> cache_filter_epoch{1};
    bool amd_logic_op_workaround{};
    u64 cached_title_program_id{~0ULL};
    bool is_ocarina_title{false};
    bool is_duskbloods_title{false};
    bool pending_write_trace_enabled{false};
    bool native_draw_capture_enabled{false};
    void SyncCachedProgramId() noexcept;

    struct PendingVolumeClear {
        VkImage image;
        u32 level;
        VkRect2D rect;
        u32 first_slice; ///< Absolute first slice in the 3D VkImage (base_layer + clear.layer)
        u32 count;
        size_t slice_bytes;
        bool active;
    };
    PendingVolumeClear pending_volume_clear{};
    vk::Buffer zero_volume_buffer;
    size_t zero_volume_buffer_size{};
    std::vector<std::pair<u64, vk::Buffer>> retired_zero_volume_buffers;
    void EnsureZeroVolumeBuffer(size_t required_bytes);
    void FlushPendingVolumeClear();

    /// Clears a 3D color target whose slices the framebuffer can't reach. Returns true when handled.
    bool ClearVolumeSlices(const Tegra::Engines::Maxwell3D::Regs& regs,
                           const Framebuffer* framebuffer, u32 first_slice, u32 slice_count);
    void FrameDumpPass(const Framebuffer* framebuffer);
    /// EDEN_NX2_PENDING_WRITE_TRACE: logs bound buffer ranges with collected, unapplied CPU writes.
    void TracePendingCpuWrites(bool compute, std::span<const u64> shader_hashes);
    bool OcarinaTemporalEnabled() const;
    /// Offsets the viewport of Ocarina's scene draws (depth-tested, into the scene depth) by a
    /// sub-pixel amount that changes every frame while FSR replaces the game's upscale, so FSR
    /// gets new sample positions each frame (the game renders without jitter). The offset goes to
    /// FSR with the frame.
    void UpdateOcarinaJitter();
    bool TryOcarinaUpscale(const ComputePipeline& pipeline, u64 native_key, bool replace);
    void ReadOcarinaActor(struct OcarinaActorMesh& mesh);
    /// Records the uniform and storage buffers of the current draw or dispatch for the frame dump.
    bool FrameDumpBuffers(bool compute, std::span<const u64> shader_hashes);

    Tegra::GPU& gpu;
    Tegra::MaxwellDeviceMemoryManager& device_memory;

    const Device& device;
    MemoryAllocator& memory_allocator;
    StateTracker& state_tracker;
    s32 bound_channel_id = -1;
    Scheduler& scheduler;

    StagingBufferPool staging_pool;
    DescriptorPool descriptor_pool;
    GuestDescriptorQueue guest_descriptor_queue;
    /// EDEN_NX2_RENDER_UNLEND: the back's buffer entries of the draw it unlends.
    std::optional<GuestDescriptorQueue> unlend_capture;
    GuestDescriptorQueue& UnlendCapture();
    ComputePassDescriptorQueue compute_pass_descriptor_queue;
    DescriptorBufferRing descriptor_buffer_ring;
    BlitImageHelper blit_image;
    RenderPassCache render_pass_cache;

    TextureCacheRuntime texture_cache_runtime;
    TextureCache texture_cache;
    BufferCacheRuntime buffer_cache_runtime;
    BufferCache buffer_cache;
    QueryCacheRuntime query_cache_runtime;
    QueryCache query_cache;
    PipelineCache pipeline_cache;
    AccelerateDMA accelerate_dma;
    FenceManager fence_manager;
    FrameDump frame_dump;

    boost::container::static_vector<u32, MAX_IMAGE_VIEWS> image_view_indices;
    std::array<VideoCommon::ImageViewId, MAX_IMAGE_VIEWS> image_view_ids;
    boost::container::static_vector<VkSampler, MAX_TEXTURES> sampler_handles;

    u32 draw_counter = 0;
    u64 last_flush_submit_serial = 0;
    bool last_tfb_enabled{false};
    struct DuskTrackedTargets {
        Tegra::Engines::Fermi2D::Surface velocity{}; ///< address 0: nothing tracked
        bool has_depth{};
        Tegra::Engines::Maxwell3D::Regs::Zeta zeta{};
        Tegra::Engines::Maxwell3D::Regs::ZetaSize zeta_size{};
        Tegra::Texture::MsaaMode msaa{};
        std::optional<bool> depth_reversed;
        bool fresh{}; ///< drawn since the last take
        bool scanned_valid{};
        u64 scanned_rt_serial{};
        const Tegra::Engines::Maxwell3D* scanned_maxwell3d{};
        Tegra::Texture::MsaaMode scanned_msaa{};
        std::optional<std::chrono::steady_clock::time_point> last_taken;
    } dusk_targets;
    std::optional<u64> oot_camera_sample_frame;
    /// Why this frame's largest scene-target draw with a camera buffer gave no camera.
    struct OcarinaCameraRefusal {
        u64 frame{};
        const char* reason{};
        f32 camera_width{}, camera_height{};
        u32 target_width{}, target_height{};
    };
    std::optional<OcarinaCameraRefusal> oot_camera_refusal;
    mutable std::optional<VideoCommon::OcarinaUpscaleBackend> oot_backend;
    /// The game started at the DLSS Performance render scale (1920x1080).
    bool oot_performance_scale{};
    struct OcarinaMotionTrace {
        const Tegra::MemoryManager* camera_channel{};
        const Tegra::MemoryManager* depth_channel{};
        u64 depth_frame{};
        GPUVAddr depth_address{};
        u32 depth_tic{};
        VkExtent2D extent{};
        /// The scene render targets' size: larger than the extent where the game pads them.
        VkExtent2D image_extent{};
        std::array<f32, 16> current{};
        std::array<f32, 16> previous{};

        /// Whether an image holds the whole scene: the game samples padded targets through
        /// descriptors of the scene's own size.
        [[nodiscard]] bool SceneSized(u32 width, u32 height) const noexcept {
            return (width == extent.width || width == image_extent.width) &&
                   (height == extent.height || height == image_extent.height);
        }
    } oot_motion;
    std::unique_ptr<class OcarinaUpscaler> oot_live_dlss;
    bool oot_live_failed{};
    const char* oot_fallback_reason{};
    u32 oot_fallback_repeats{};
    std::optional<u64> oot_dlss_frame;
    std::array<f32, 2> oot_jitter_applied{}; ///< in the viewport state now (render pixels)
    std::array<f32, 2> oot_jitter_offset{};  ///< what oot_jitter_frame's scene draws used
    std::optional<u64> oot_jitter_frame;
    u32 oot_jitter_phases{8}; ///< Halton sequence length for the last FSR frame's scale
    std::optional<u64> oot_4k_scene_frame;
    VkImage oot_4k_guest_present{};
    std::optional<u64> oot_effects_frame;
    GPUVAddr oot_effects_address{};
    VideoCommon::ImageViewId oot_effects_view{};
    u32 oot_effects_generation{};
    u32 oot_effects_stale_warnings{};
    struct OcarinaActorPose {
        u64 frame{};
        const Tegra::MemoryManager* channel{};
        GPUVAddr vertex{};
        GPUVAddr indices{};
        s32 base_vertex{};
        std::array<f32, 4> origin{};
        std::array<f32, 280 * 12> bones{};
    } oot_actor, oot_previous_actor;
    /// Debug server draw_skip / EDEN_NX2_DRAW_SKIP, and the index of the next draw in this frame.
    std::optional<VideoCore::Nx2Debug::DrawFilter> draw_filter;
    u32 debug_draw_index = 0;
    /// Debug server draw_list: the request being recorded this frame, and its draws.
    std::optional<u64> draw_list_id;
    std::vector<VideoCore::Nx2Debug::DrawRecord> draw_list;
    struct OcarinaCameraFacts {
        VideoCommon::OcarinaCameraBuffer values;
        bool gpu_written;
    };
    /// What Ocarina's temporal trackers read from guest memory and the buffer cache at a draw,
    /// taken at the draw's place in the stream (by the back for an unlent draw). GPURender applies
    /// it with its render targets to the Ocarina state, which only it changes.
    struct OcarinaDrawFacts {
        Tegra::MemoryManager* channel{};
        std::optional<OcarinaCameraFacts> camera;
        std::optional<OcarinaActorPose> actor;
    };
    void TrackOcarinaDraw(u64 shader_hash, bool is_indexed, bool is_indirect);
    [[nodiscard]] const ImageView* OcarinaCameraTarget() const;
    [[nodiscard]] std::optional<OcarinaCameraFacts> CaptureOcarinaCamera();
    void ApplyOcarinaCamera(const ImageView& color, const OcarinaCameraFacts& camera,
                            const Tegra::MemoryManager* channel);
    [[nodiscard]] std::optional<OcarinaActorPose> CaptureOcarinaActor();
    void ApplyOcarinaActor(const OcarinaActorPose& pose);
    [[nodiscard]] std::unique_ptr<OcarinaDrawFacts> CaptureOcarinaFacts(u64 shader_hash,
                                                                        bool is_indexed,
                                                                        bool is_indirect);
    void ApplyOcarinaFacts(const OcarinaDrawFacts& facts);
    u64 render_trace_frame = 0;
    u32 render_trace_draws = 0;
    u32 render_trace_clears = 0;
    bool pending_native_work{};
    bool mesh_draw{}; ///< the draw being prepared uses a task/mesh pipeline
    /// Fragment output components the dynamic color write mask was last recorded with
    u32 last_color_output_mask{};
    u32 last_integer_targets{};
    /// The render targets' formats the integer mask above was taken from
    u64 last_target_formats{};
    VideoCommon::OotNetwork::BypassState oot_network_bypass;
    u32 mesh_emulation_groups{};             ///< mesh workgroups of the emulated draw
    u32 mesh_emulation_vertices_per_group{}; ///< 0 unless the draw is an emulated mesh draw
    /// Mesh emulation diagnostics with a task program: one draw's distribution arguments.
    struct {
        std::span<const u8> args;
        u64 tick{};
        u32 tasks{};
        u32 capacity{};
        bool pending{};
    } mesh_task_probe;
    /// With a task program: the vkCmdDrawIndirect arguments the distribution pass writes.
    struct {
        VkBuffer buffer{};
        VkDeviceSize offset{};
    } mesh_emulation_indirect;
    /// Mesh emulation diagnostics: one draw's output, read back once the GPU has written it.
    struct MeshEmulationProbe {
        std::span<const u8> data;
        u64 tick{};
        u64 frame{};
        u32 groups{};
        u32 block_words{};
        u32 vertex_lines{};
        u32 max_vertices{};
        u32 max_primitives{};
        u32 primitive_vertices{3};
        std::array<u32, 4> position_lines{};
        bool pending{};
    } mesh_probe;
    void ReadMeshEmulationProbe();
    /// Mesh emulation with a task program: the output arena every task draw of a submission
    /// allocates its mesh workgroups from, and its host-visible counter of allocated words.
    struct MeshArena {
        vk::Buffer buffer;
        vk::Buffer counter;
        u64 size{};
        u64 tick{};
        bool counted{}; ///< the counter of its last submission was read
    };
    std::vector<MeshArena> mesh_arenas;
    size_t mesh_arena_current{~size_t{}};
    u64 mesh_arena_size{64ULL << 20};
    /// The current submission's arena, after its counter is reset.
    const MeshArena& AcquireMeshArena();
    /// Mesh emulation: the draw's staging buffers, held until its commands are recorded.
    /// Configure can submit (an ASTC decode, a full descriptor buffer ring), so the tick when
    /// they were requested may be older than the submission that writes them.
    boost::container::static_vector<StagingBufferRef, 4> mesh_draw_buffers;
    bool mesh_arena_used{};
    void ReleaseMeshEmulationBuffers();

    /// Fast draw (nx2_fast_draw.h): what the last recorded draw left bound.
    struct ReusableDraw {
        GraphicsPipeline* pipeline{};
        const Tegra::Engines::Maxwell3D* maxwell3d{};
        u64 serial{};
        u64 map_serial{};
        u64 tick{};
        u64 render_pass{};
        Maxwell::PrimitiveTopology topology{};
        bool is_indexed{};
    };
    enum class FullDraw : u8 {
        NoCandidate,
        Kind,
        StateChanged,
        Submitted,
        RenderPass,
        DeltaPipeline,
        HandleBind,
        HandleData,
        SampledImages,
        ComputedHandles,
        VertexInput,
        Count,
    };
    /// Why a recorded draw can't be followed by a delta draw.
    enum class Ineligible : u8 {
        Indirect,
        Mesh,
        NotBuilt,
        WritesImages,
        TransformFeedback,
        InlineIndex,
        Quads,
        Repacked,
        NoRenderPass,
        PipelineNotBound,
        OffBackThread,
        Count,
    };
    enum class DrawPath : u8 { Full, Delta, Count };
    struct FastDrawStats {
        u64 delta{};
        std::array<u64, static_cast<size_t>(FullDraw::Count)> full{};
        std::array<u64, static_cast<size_t>(Ineligible::Count)> ineligible{};
        /// PrepareDraw time and draws per path.
        std::array<u64, static_cast<size_t>(DrawPath::Count)> prepare_ns{};
        std::array<u64, static_cast<size_t>(DrawPath::Count)> prepare_draws{};
        /// EDEN_NX2_FAST_DRAW_VERIFY
        u64 verified{};
        u64 pipeline_mismatches{};
        u64 view_mismatches{};
        u64 binding_mismatches{};
        /// Draws whose recorded dynamic vertex input isn't what the registers give.
        u64 vertex_input_mismatches{};
        /// DeltaPipeline draws by GraphicsPipeline::DeltaDrawBlocker.
        std::array<u64, static_cast<size_t>(GraphicsPipeline::DeltaBlocker::Count)> delta_blockers{};
        /// StateChanged draws by the reason of the last break, and by its 3D method.
        std::array<u64, static_cast<size_t>(VideoCommon::Nx2FastDraw::Reason::Count)> breaks{};
        std::array<u32, Maxwell::NUM_REGS> break_methods{};
        u64 window_start{};
    };
    /// The pipeline the draw can take the delta path with, or null for a full resolve. Clears
    /// the remembered draw either way: only a recorded draw remembers one again.
    GraphicsPipeline* TakeReusableDraw(bool is_indexed, bool is_indirect);
    /// Writes the GPU-written list word `real` over its placeholder `value` at `device_addr`
    /// (Nx2ListIndirect), unless something wrote the word since, and tells the caches.
    bool Nx2LandOwedWord(DAddr device_addr, u32 value, u32 real);

    /// The buffer half of an inline upload: uploads into GPU-written buffer data. Whether it
    /// uploaded.
    bool InlineBufferHalf(DAddr cpu_addr, size_t copy_size, std::span<const u8> memory, bool defer);
    void TraceInlineToMemory(GPUVAddr address, size_t copy_size, std::span<const u8> memory,
                             std::optional<DAddr> cpu_addr);
    /// The back (EDEN_NX2_RENDER_POST_INLINE): writes guest memory and runs the buffer half
    /// itself, and posts GPURender's half (the collected uploads, the query and image
    /// invalidations). False to lend the call: an upload over a shader page.
    bool PostInlineToMemory(GPUVAddr address, size_t copy_size, std::span<const u8> memory);
    VideoCommon::CommandArena inline_commands;
    /// The back (EDEN_NX2_RENDER_POST_CONDITIONAL): a dynamic render enable may have set host
    /// conditional rendering since the last end it posted.
    bool host_conditional_may_be_set{true};
    /// The back (EDEN_NX2_RENDER_FLUSH_E): flush answers given without a lend, for the sampled
    /// check (EDEN_NX2_RENDER_VERIFY_EVERY).
    u64 back_flush_answers{};
    void VerifyBackFlushAnswer(DAddr addr, u64 size, VideoCommon::CacheType which);

    void InvalidateCachedWrites(std::span<const std::pair<DAddr, std::size_t>> sequences,
                                bool constant_buffer_data, bool buffer_half_only);
    /// The back (EDEN_NX2_RENDER_INVAL_E): whether it applies these writes' buffer half itself.
    /// No range is on a page a shader was registered on, nor a page holding GPU-written buffer
    /// data. A range on an image or query page lends the call, or with
    /// EDEN_NX2_RENDER_POST_INVAL posts GPURender's half (the caches in rest); otherwise the
    /// writes are stamped for GPURender's uploads. With gpu_written (EDEN_NX2_RENDER_GATHER_E), a
    /// range on GPU-written buffer data stays when the buffer cache uploads it into its buffer.
    template <typename Size>
    bool BackTakesInvalidation(std::span<const std::pair<DAddr, Size>> ranges,
                               VideoCommon::GpuSplit::InvalSite site, VideoCommon::CacheType rest,
                               bool gpu_written = false);
    /// The back (EDEN_NX2_RENDER_GATHER_E): a gather's uploads into GPU-written buffer data.
    VideoCommon::CommandArena gather_commands;
    /// The back (EDEN_NX2_RENDER_LIST_WORDS_E): whether it records a list word snapshot or owed
    /// word itself, collected into list_word_commands.
    bool ListWordsOnBack();
    /// Posts list_word_commands; noted is an owed word's arena stamp (0: none).
    void PostListWords(bool snapshot, u64 noted);
    VideoCommon::CommandArena list_word_commands;
    /// Whether the draw TakeReusableDraw took still holds once the caches are locked (serial and
    /// map_serial as read then), and the images it samples need no preparing.
    bool DeltaStillHolds(u64 serial, u64 map_serial);
    void NoteResolvedDraw(GraphicsPipeline* pipeline, bool is_indexed, bool is_indirect, u64 serial,
                          u64 map_serial);
    void ReportFastDraws();

    /// EDEN_NX2_DRAW_REUSE_PROBE: a configured draw's key (state that rarely changes between
    /// frames, leaving out uniform buffers) was in the previous frame, only earlier in this one,
    /// or in neither.
    enum class DrawReuse : u8 { Hit, Repeat, Miss, Count };
    struct DrawReuseProbe {
        std::unordered_set<u64> previous_frame;
        std::unordered_set<u64> frame;
        std::array<std::array<u64, static_cast<size_t>(DrawPath::Count)>,
                   static_cast<size_t>(DrawReuse::Count)>
            draws{}, prepare_ns{};
        u64 gate_ns{}; ///< Full-path hits: their PrepareDraw time over 1.1 us
        u64 probe_ns{}; ///< NoteDrawReuse's own time, left out of prepare_ns
        u64 frames{};
        u64 window_start{};
    };
    /// Classifies the draw just configured with `pipeline` and adds its key to the frame's.
    DrawReuse NoteDrawReuse(const GraphicsPipeline& pipeline, bool is_indexed);
    void TickDrawReuse();
    DrawReuseProbe draw_reuse;

    ReusableDraw reusable_draw;
    ReusableDraw taken_draw; ///< The draw TakeReusableDraw last returned the pipeline of
    std::array<u32, Maxwell::MaxShaderStage> delta_rebound_handle_binds{};
    bool delta_has_rebound_handles{};
    /// Device memory of the constant buffers TakeReusableDraw checks for texture handle writes.
    std::array<std::array<VideoCommon::Nx2FastDraw::DeviceSpans, Maxwell::MaxConstBuffers>,
               Maxwell::MaxShaderStage>
        handle_spans;
    /// The constant buffer binds and data since the previous draw.
    VideoCommon::Nx2FastDraw::Delta taken_delta;
    /// taken_delta hasn't reached BeginGraphicsUniforms yet (the draw may still stop before).
    bool taken_delta_unconsumed{};
    /// Constant buffer data since the last BeginGraphicsUniforms that no delta it got holds.
    bool uniform_writes_lost{};
    FastDrawStats fast_draw_stats;
    /// Nx2FastDraw::Enabled and VerifyEnabled as the drawing thread last read them.
    bool fast_draw_on{};
    bool fast_draw_verify{};
    /// EDEN_NX2_FAST_DRAW_VERIFY: this draw passed DeltaStillHolds, so UpdateVertexInput compares
    /// the vertex input recorded last with what the registers give now.
    bool verify_vertex_input{};
    /// The draw's pipeline puts every vertex on the far plane and the game set no polygon offset
    /// for it: it gets a depth bias towards the far value and depth clamping (see
    /// UpdateDynamicStates).
    bool far_plane_draw{};
    /// EDEN_NX2_RENDER_UNLEND: the view GPURender records an unlent draw from (DrawEngine).
    Tegra::Engines::Maxwell3D* render_engine{};
    /// Set in a lent gather that reached GPURender's caches (images, queries, shaders).
    bool unlend_gather_hit{};
    /// The back forced this lent draw to compare its view (EDEN_NX2_RENDER_VERIFY_EVERY).
    bool unlend_verify_draw{};
    u64 unlend_candidates{};
    /// EDEN_NX2_RENDER_UNLEND_FAST_DELTA: the pipeline lookup of the back's last unlent draw.
    struct UnlentLookup {
        const Tegra::Engines::Maxwell3D* engine{};
        u64 lookups{};
        Maxwell::PrimitiveTopology topology{};
    };
    UnlentLookup unlent_lookup;
    /// With EDEN_NX2_RENDER_VERIFY_EVERY: the vertex input recorded last and its tick.
    VideoCommon::VertexInputKey recorded_input_key;
    u64 recorded_input_tick{};
    /// The back forced this lent clear to compare its view (EDEN_NX2_RENDER_VERIFY_EVERY).
    bool unlend_verify_clear{};
    u64 unlend_clear_candidates{};
    float depth_bias_slope_scale = 1.0f;
    VertexInputState recorded_vertex_input;
    bool vertex_input_recorded{};

    struct IndirectTrace {
        vk::Buffer readback;
        u64 tick{};
        u64 frame{};
        GPUVAddr address{};
        GPUVAddr count_address{};
        u32 max_draws{};
        u32 sampled_commands{};
        bool pending{};
        bool include_count{};
        bool byte_count{};
    };
    std::array<IndirectTrace, 8> indirect_traces;
    Common::DkbFrameTrace::RateLimit trace_rate;
    Common::DkbFrameTrace::RateLimit trace_cpu_rate;
    std::optional<Common::DkbCpuTrace::Snapshot> trace_cpu_snapshot;
    u64 trace_cpu_frame{};
    bool trace_sample_frame{true};
    u64 trace_frame{};
    u64 trace_window_frames{};
    u64 trace_draws{};
    u64 trace_skipped{};
    u64 trace_indirect{};
    u64 trace_zero_direct{};
    /// Vertex and fragment hashes of the draw being recorded, for GPU timing.
    std::pair<u64, u64> trace_draw_hashes{};
    u32 trace_captures{};
    u32 trace_capture_dropped{};
    u32 trace_failure_details{};
};

} // namespace Vulkan
