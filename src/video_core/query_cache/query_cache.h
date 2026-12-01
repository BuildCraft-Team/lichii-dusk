// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include "common/container/unordered_map.h"
#include <utility>

#include "common/assert.h"
#include "common/common_types.h"
#include "common/logging.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/gpu.h"
#include "video_core/gpu_split.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/query_cache/bank_base.h"
#include "video_core/query_cache/frame_trace.h"
#include "video_core/query_cache/query_base.h"
#include "video_core/query_cache/query_cache_base.h"
#include "video_core/query_cache/query_stream.h"
#include "video_core/query_cache/report_slots.h"
#include "video_core/query_cache/types.h"
#include "video_core/rasterizer_interface.h"

namespace VideoCommon {

using Maxwell = Tegra::Engines::Maxwell3D;

struct SyncValuesStruct {
    VAddr address;
    u64 value;
    u64 size;

    static constexpr bool GeneratesBaseBuffer = true;
};

template <typename Traits>
class GuestStreamer : public SimpleStreamer<GuestQuery> {
public:
    using RuntimeType = typename Traits::RuntimeType;

    GuestStreamer(size_t id_, RuntimeType& runtime_)
        : SimpleStreamer<GuestQuery>(id_), runtime{runtime_} {}

    virtual ~GuestStreamer() = default;

    size_t WriteCounter(VAddr address, bool has_timestamp, u32 value,
                        std::optional<u32> subreport = std::nullopt) override {
        auto new_id = BuildQuery(has_timestamp, address, static_cast<u64>(value));
        pending_sync.push_back(PendingSyncEntry{.id = new_id});
        return new_id;
    }

    void FreeWithSync(size_t query_id) override {
        if (!pending_sync.empty() && !pending_sync.back().is_immediate &&
            pending_sync.back().id == query_id) {
            auto& entry = pending_sync.back();
            auto& query = slot_queries[query_id];
            entry.id = NoQuery;
            entry.is_immediate = true;
            entry.value = SyncValuesStruct{
                .address = query.guest_address,
                .value = query.value,
                .size = static_cast<u64>(True(query.flags & QueryFlagBits::HasTimestamp) ? 8 : 4),
            };
        }
        Free(query_id);
    }

    void AddSyncValue(VAddr address, u64 value, u64 size) override {
        pending_sync.push_back(PendingSyncEntry{
            .id = NoQuery,
            .value{address, value, size},
            .is_immediate = true,
        });
    }

    void ForgetPendingSync(size_t query_id) override {
        if (!pending_sync.empty() && !pending_sync.back().is_immediate &&
            pending_sync.back().id == query_id) {
            pending_sync.pop_back();
        }
    }
    bool HasPendingSync() const override {
        return !pending_sync.empty();
    }

    /// Collects active pending sync entries into scratch storage without clearing pending_sync.
    std::span<const SyncValuesStruct> CollectPendingSyncValues() {
        sync_values_scratch.clear();
        for (const PendingSyncEntry& entry : pending_sync) {
            if (entry.is_immediate) {
                sync_values_scratch.push_back(entry.value);
                continue;
            }
            const auto& query = slot_queries[entry.id];
            if (True(query.flags & QueryFlagBits::IsRewritten) ||
                True(query.flags & QueryFlagBits::IsInvalidated)) {
                continue;
            }
            sync_values_scratch.emplace_back(SyncValuesStruct{
                .address = query.guest_address,
                .value = query.value,
                .size = static_cast<u64>(
                    True(query.flags & QueryFlagBits::HasTimestamp) ? 8 : 4)});
        }
        return sync_values_scratch;
    }

    void ClearPrunedPendingSync() {
        pending_sync.clear();
        sync_values_scratch.clear();
    }

    void ClearSyncValuesScratch() {
        sync_values_scratch.clear();
    }

    /// Returns true if pending_sync had no entries targeting a page registered in BufferCache
    /// (and cleared pending_sync so NotifyWFI / CommitAsyncFlushes can skip GPU sync & barriers).
    bool PruneIfUnregistered() {
        if (pending_sync.empty()) {
            return true;
        }
        if constexpr (requires {
                          runtime.HasRegisteredGuestSync(
                              std::span<const SyncValuesStruct>{sync_values_scratch});
                      }) {
            const auto values = CollectPendingSyncValues();
            const bool any_registered =
                !values.empty() && runtime.HasRegisteredGuestSync(values);
            sync_values_scratch.clear();
            if (!any_registered) {
                pending_sync.clear();
                return true;
            }
            return false;
        }
        return false;
    }

    void SyncWrites() override {
        if (pending_sync.empty()) {
            return;
        }
        if (VideoCommon::GpuSplit::PlayingUnlent()) [[unlikely]] {
            VideoCommon::GpuSplit::Get().NoteGuestSyncUnlent();
        }
        sync_values_scratch.clear();
        sync_values_scratch.reserve(pending_sync.size());
        for (const PendingSyncEntry& entry : pending_sync) {
            if (entry.is_immediate || entry.id == NoQuery) {
                sync_values_scratch.push_back(entry.value);
                continue;
            }
            auto& query = slot_queries[entry.id];
            if (True(query.flags & QueryFlagBits::IsRewritten) ||
                True(query.flags & QueryFlagBits::IsInvalidated)) {
                continue;
            }
            query.flags |= QueryFlagBits::IsHostSynced;
            sync_values_scratch.emplace_back(SyncValuesStruct{
                .address = query.guest_address,
                .value = query.value,
                .size = static_cast<u64>(True(query.flags & QueryFlagBits::HasTimestamp) ? 8 : 4)});
        }
        pending_sync.clear();
        if (!sync_values_scratch.empty()) {
            runtime.template SyncValues<SyncValuesStruct>(sync_values_scratch);
            sync_values_scratch.clear();
        }
    }

private:
    static constexpr size_t NoQuery = ~size_t{0};
    struct PendingSyncEntry {
        size_t id{};
        SyncValuesStruct value{};
        bool is_immediate{};
    };
    RuntimeType& runtime;
    std::vector<PendingSyncEntry> pending_sync;
    std::vector<SyncValuesStruct> sync_values_scratch;
};

template <typename Traits>
class StubStreamer : public GuestStreamer<Traits> {
public:
    using RuntimeType = typename Traits::RuntimeType;

    StubStreamer(size_t id_, RuntimeType& runtime_, u32 stub_value_)
        : GuestStreamer<Traits>(id_, runtime_), stub_value{stub_value_} {}

    ~StubStreamer() override = default;

    size_t WriteCounter(VAddr address, bool has_timestamp, [[maybe_unused]] u32 value,
                        std::optional<u32> subreport = std::nullopt) override {
        size_t new_id =
            GuestStreamer<Traits>::WriteCounter(address, has_timestamp, stub_value, subreport);
        return new_id;
    }

private:
    u32 stub_value;
};

template <typename Traits>
struct QueryCacheBase<Traits>::QueryCacheBaseImpl {
    using RuntimeType = typename Traits::RuntimeType;

    QueryCacheBaseImpl(QueryCacheBase<Traits>* owner_, VideoCore::RasterizerInterface& rasterizer_,
                       Tegra::MaxwellDeviceMemoryManager& device_memory_, RuntimeType& runtime_,
                       Tegra::GPU& gpu_)
        : owner{owner_}, rasterizer{rasterizer_}, device_memory{device_memory_}, runtime{runtime_},
          gpu{gpu_} {
        streamer_mask = 0;
        for (size_t i = 0; i < static_cast<size_t>(QueryType::MaxQueryTypes); i++) {
            streamers[i] = runtime.GetStreamerInterface(static_cast<QueryType>(i));
            if (streamers[i]) {
                streamer_mask |= 1ULL << streamers[i]->GetId();
            }
        }
    }

    template <typename Func>
    void ForEachStreamerIn(u64 mask, Func&& func) {
        static constexpr bool RETURNS_BOOL =
            std::is_same_v<std::invoke_result_t<Func, StreamerInterface*>, bool>;
        while (mask != 0) {
            size_t position = std::countr_zero(mask);
            mask &= ~(1ULL << position);
            if constexpr (RETURNS_BOOL) {
                if (func(streamers[position])) {
                    return;
                }
            } else {
                func(streamers[position]);
            }
        }
    }

    template <typename Func>
    void ForEachStreamer(Func&& func) {
        ForEachStreamerIn(streamer_mask, func);
    }

    QueryBase* ObtainQuery(QueryCacheBase<Traits>::QueryLocation location) {
        size_t which_stream = location.stream_id.Value();
        auto* streamer = streamers[which_stream];
        if (!streamer) {
            return nullptr;
        }
        return streamer->GetQuery(location.query_id.Value());
    }

    QueryCacheBase<Traits>* owner;
    VideoCore::RasterizerInterface& rasterizer;
    Tegra::MaxwellDeviceMemoryManager& device_memory;
    RuntimeType& runtime;
    Tegra::GPU& gpu;
    std::array<StreamerInterface*, static_cast<size_t>(QueryType::MaxQueryTypes)> streamers;
    u64 streamer_mask;
    std::atomic<u64> pending_sync_mask{0};
    std::atomic<u64> unsynced_queries_mask{0};
    bool pending_fence_has_reports{false};
    std::mutex flush_guard;
    std::deque<u64> flushes_pending;
    std::vector<QueryCacheBase<Traits>::QueryLocation> pending_unregister;
    /// UnregisterPending's ids to free, by streamer, kept with their capacity.
    std::array<std::vector<size_t>, static_cast<size_t>(QueryType::MaxQueryTypes)>
        unregister_scratch;
};

template <typename Traits>
QueryCacheBase<Traits>::QueryCacheBase(Tegra::GPU& gpu_,
                                       VideoCore::RasterizerInterface& rasterizer_,
                                       Tegra::MaxwellDeviceMemoryManager& device_memory_,
                                       RuntimeType& runtime_)
    : cached_queries{} {
    impl = std::make_unique<QueryCacheBase<Traits>::QueryCacheBaseImpl>(
        this, rasterizer_, device_memory_, runtime_, gpu_);
    if constexpr (requires { runtime_.SetFastStateHooks(&hcr_active, &zpass_active); }) {
        runtime_.SetFastStateHooks(&hcr_active, &zpass_active);
    }
}

template <typename Traits>
void QueryCacheBase<Traits>::OnBufferCreated(DAddr cpu_addr, u64 size) {
    if (size == 0 || !page_filter.Any(cpu_addr, size)) [[likely]] {
        return;
    }
    if constexpr (requires {
                      impl->runtime.SyncHostQueriesOnBufferCreated(
                          std::span<HostQueryBase* const>{});
                  }) {
        std::vector<HostQueryBase*> queries_to_sync;
        constexpr u32 samples_stream_id = static_cast<u32>(QueryType::ZPassPixelCount64);
        IterateCache<false>(cpu_addr, size, [&](QueryLocation location) {
            if (location.stream_id.Value() != samples_stream_id) {
                return;
            }
            auto* query = impl->ObtainQuery(location);
            if (!query) {
                return;
            }
            if (True(query->flags & QueryFlagBits::IsHostManaged) &&
                False(query->flags & QueryFlagBits::IsHostSynced) &&
                False(query->flags & QueryFlagBits::IsGuestSynced) &&
                False(query->flags & QueryFlagBits::IsInvalidated) &&
                False(query->flags & QueryFlagBits::IsRewritten)) {
                queries_to_sync.push_back(static_cast<HostQueryBase*>(query));
            }
        });
        if (!queries_to_sync.empty()) {
            impl->runtime.SyncHostQueriesOnBufferCreated(queries_to_sync);
        }
    }
}

template <typename Traits>
QueryCacheBase<Traits>::~QueryCacheBase() = default;

template <typename Traits>
void QueryCacheBase<Traits>::CounterEnable(QueryType counter_type, bool is_enabled) {
    VideoCommon::GpuSplit::RenderOwned("QueryCache::CounterEnable");
    size_t index = static_cast<size_t>(counter_type);
    StreamerInterface* streamer = impl->streamers[index];
    if (!streamer) [[unlikely]] {
        UNREACHABLE();
        return;
    }
    if (is_enabled) {
        streamer->StartCounter();
    } else {
        streamer->PauseCounter();
    }
}

template <typename Traits>
void QueryCacheBase<Traits>::CounterClose(QueryType counter_type) {
    size_t index = static_cast<size_t>(counter_type);
    StreamerInterface* streamer = impl->streamers[index];
    if (!streamer) [[unlikely]] {
        UNREACHABLE();
        return;
    }
    streamer->CloseCounter();
}

template <typename Traits>
void QueryCacheBase<Traits>::CounterReset(QueryType counter_type) {
    VideoCommon::GpuSplit::RenderOwned("QueryCache::CounterReset");
    size_t index = static_cast<size_t>(counter_type);
    StreamerInterface* streamer = impl->streamers[index];
    if (!streamer) [[unlikely]] {
        UNIMPLEMENTED();
        return;
    }
    streamer->ResetCounter();
}

template <typename Traits>
void QueryCacheBase<Traits>::BindToChannel(s32 id) {
    VideoCommon::ChannelSetupCaches<VideoCommon::ChannelInfo>::BindToChannel(id);
    impl->runtime.Bind3DEngine(maxwell3d);
}

template <typename Traits>
void QueryCacheBase<Traits>::CounterReport(GPUVAddr addr, QueryType counter_type,
                                           QueryPropertiesFlags flags, u32 payload, u32 subreport,
                                           const PostedReport* posted) {
    VideoCommon::GpuSplit::RenderOwned("QueryCache::CounterReport");
    const bool has_timestamp = True(flags & QueryPropertiesFlags::HasTimeout);
    const bool is_fence = True(flags & QueryPropertiesFlags::IsAFence);
    const bool mirrored = True(flags & QueryPropertiesFlags::Nx2Mirror);
    const auto requested_type = counter_type;
    static const GPUVAddr watch = [] {
        const char* value = std::getenv("EDEN_NX2_SEM_WATCH");
        return value ? GPUVAddr{std::strtoull(value, nullptr, 16)} : GPUVAddr{};
    }();
    if (static const bool trace = std::getenv("EDEN_NX2_QUERY_TRACE") != nullptr;
        trace || (watch != 0 && (addr & ~GPUVAddr{0xf}) == watch)) {
        LOG_INFO(HW_GPU, "nx2 report addr={:#x} type={} flags={:#x} payload={:#x} as={} device={:#x}", addr,
                 static_cast<u32>(counter_type), static_cast<u32>(flags), payload, gpu_memory->GetID(),
                 gpu_memory->GpuToCpuAddress(addr).value_or(0));
    }
    size_t streamer_id = static_cast<size_t>(counter_type);
    auto* streamer = impl->streamers[streamer_id];
    if (streamer == nullptr) [[unlikely]] {
        counter_type = QueryType::Payload;
        payload = 1U;
        streamer_id = static_cast<size_t>(counter_type);
        streamer = impl->streamers[streamer_id];
    }
    auto cpu_addr_opt = gpu_memory->GpuToCpuAddress(addr);
    if (posted) {
        if (cpu_addr_opt != posted->device) [[unlikely]] {
            VideoCommon::GpuSplit::Get().NotePostedReportMoved();
        }
        cpu_addr_opt = posted->device;
    }
    if (const u64 trace = QueryTrace::Sample(QueryTrace::Event::Request)) {
        LOG_INFO(HW_GPU,
                 "DKB_QUERY request n={} as={} gpu={:#x} device={:#x} mapped={} type={} "
                 "effective_type={} flags={:#x} payload={:#x} subreport={}",
                 trace, gpu_memory->GetID(), addr, cpu_addr_opt.value_or(0),
                 cpu_addr_opt.has_value(), static_cast<u32>(requested_type),
                 static_cast<u32>(counter_type), static_cast<u32>(flags), payload, subreport);
    }
    if (!cpu_addr_opt) [[unlikely]] {
        return;
    }
    DAddr cpu_addr = *cpu_addr_opt;
    if (!is_fence && !Settings::IsGPULevelHigh() && counter_type == QueryType::Payload) {
        // Synced by value: a query freed here could be built again before the sync reads it.
        WriteImmediate(addr, cpu_addr, payload, has_timestamp, mirrored);
        streamer->AddSyncValue(cpu_addr, payload, has_timestamp ? 8 : 4);
        impl->pending_sync_mask.fetch_or(u64{1} << streamer_id, std::memory_order_release);
        return;
    }
    const size_t new_query_id = streamer->WriteCounter(cpu_addr, has_timestamp, payload, subreport);
    if (posted && posted->by_value) {
        streamer->ForgetPendingSync(new_query_id);
    }
    {
        u64 sync_bits = 0;
        u64 unsynced_bits = 0;
        const u64 touched_mask = (u64{1} << streamer_id) | streamer->GetDependenceMask();
        impl->ForEachStreamerIn(touched_mask, [&](StreamerInterface* s) {
            const u64 bit = u64{1} << s->GetId();
            if (s->HasPendingSync()) {
                sync_bits |= bit;
            }
            if (s->HasUnsyncedQueries()) {
                unsynced_bits |= bit;
            }
        });
        if (sync_bits != 0) {
            impl->pending_sync_mask.fetch_or(sync_bits, std::memory_order_release);
        }
        if (unsynced_bits != 0) {
            impl->unsynced_queries_mask.fetch_or(unsynced_bits, std::memory_order_release);
        }
    }
    auto* query = streamer->GetQuery(new_query_id);
    if (is_fence) {
        query->flags |= QueryFlagBits::IsFence;
    }
    QueryLocation query_location{};
    query_location.stream_id.Assign(static_cast<u32>(streamer_id));
    query_location.query_id.Assign(static_cast<u32>(new_query_id));
    const auto gen_caching_indexing = [](VAddr cur_addr) {
        return std::make_pair<u64, u32>(cur_addr >> Core::DEVICE_PAGEBITS,
                                        static_cast<u32>(cur_addr & Core::DEVICE_PAGEMASK));
    };
    const u64 report_size = has_timestamp ? 16 : 4;
    // #1099 (#337 perf regression): a fence-flagged payload release writes a constant, so at low
    // accuracy with Default fences it stays synchronized as before #337: its fence may be skipped
    // and the query freed at once. Only reports of GPU counters wait for their fence to run. A
    // release over a report still pending waits too, so the older report can't land after it.
    const bool is_synced = !posted && SyncPayloadReleasesEnabled() && is_fence &&
                           counter_type == QueryType::Payload &&
                           !HoldsQueries(cpu_addr, report_size);
    // Written later: the buffer cache keeps GPU writes over it until then (NoteReportPending).
    // A synchronized release is written inside SignalFence, before any later GPU work.
    if (!posted && !is_synced && VideoCommon::GpuSplit::TracksPendingReports()) {
        NotePendingReport(cpu_addr);
    }
    const bool report_noted =
        posted ? posted->noted : (!is_synced && impl->rasterizer.NoteReportPending(cpu_addr, report_size));
    // What the operation needs, small enough for MSVC's std::function to hold without allocating:
    // a report per draw (Ocarina of Time's occlusion counts) allocated one each. Host pointers are
    // looked up when it runs.
    struct ReportOp {
        QueryBase* query;
        DAddr cpu_addr;
        GPUVAddr addr;
        QueryLocation location;
        u32 asid;
        u8 counter_type;
        bool mirrored;
        bool wide;
        bool noted;
        bool synced;
    };
    const ReportOp report_op{
        .query = query,
        .cpu_addr = cpu_addr,
        .addr = addr,
        .location = query_location,
        .asid = static_cast<u32>(gpu_memory->GetID()),
        .counter_type = static_cast<u8>(counter_type),
        .mirrored = mirrored,
        .wide = has_timestamp,
        .noted = report_noted,
        .synced = is_synced,
    };
    const auto operation_body = [this, op = report_op] {
        const DAddr op_cpu_addr = op.cpu_addr;
        const GPUVAddr op_addr = op.addr;
        const size_t asid = op.asid;
        const QueryType op_counter_type = static_cast<QueryType>(op.counter_type);
        const bool op_mirrored = op.mirrored;
        const u64 op_report_size = op.wide ? 16 : 4;
        const QueryLocation op_location = op.location;
        QueryBase* const query_base = op.query;
        auto* const op_streamer = impl->streamers[op_location.stream_id.Value()];
        SCOPE_EXIT {
            if (op.noted) {
                impl->rasterizer.FinishReport(op_cpu_addr, op_report_size);
            }
            // Written or discarded: FlushQueryResults' lean wait stops waiting for it.
            VideoCommon::ReportSlots::Complete(op_cpu_addr);
            if (!op.synced && VideoCommon::GpuSplit::TracksPendingReports() &&
                !NoteReportLanded(op_cpu_addr)) [[unlikely]] {
                VideoCommon::GpuSplit::Get().NoteReportLandedUntracked();
            }
        };
        if (True(query_base->flags & QueryFlagBits::IsInvalidated)) {
            if (const u64 trace = QueryTrace::Sample(QueryTrace::Event::Discard)) {
                LOG_INFO(HW_GPU,
                         "DKB_QUERY discard n={} as={} gpu={:#x} device={:#x} type={} "
                         "reason=invalidated flags={:#x}",
                         trace, asid, op_addr, op_cpu_addr, static_cast<u32>(op_counter_type),
                         static_cast<u32>(query_base->flags));
            }
            if (!op.synced) {
                impl->pending_unregister.push_back(op_location);
            }
            return;
        }
        if (False(query_base->flags & QueryFlagBits::IsFinalValueSynced)) [[unlikely]] {
            if (const u64 trace = QueryTrace::Sample(QueryTrace::Event::Discard)) {
                LOG_INFO(HW_GPU,
                         "DKB_QUERY discard n={} as={} gpu={:#x} device={:#x} type={} "
                         "reason=unsynchronized flags={:#x}",
                         trace, asid, op_addr, op_cpu_addr, static_cast<u32>(op_counter_type),
                         static_cast<u32>(query_base->flags));
            }
            LOG_ERROR(HW_GPU,
                      "Query report value not synchronized. Consider increasing GPU accuracy.");
            if (!op.synced) {
                impl->pending_unregister.push_back(op_location);
            }
            return;
        }
        query_base->value += op_streamer->GetAmendValue();
        op_streamer->SetAccumulationValue(query_base->value);
        FinishReads(op_cpu_addr, op_report_size);
        if (op.synced && Tegra::Nx2MayBeGpuWritten(op_cpu_addr, op_report_size)) [[unlikely]] {
            impl->rasterizer.DiscardPendingBufferDownloads(op_cpu_addr, op_report_size);
        }
        u8* const op_pointer = impl->device_memory.template GetPointer<u8>(op_cpu_addr);
        u8* const op_pointer_timestamp =
            impl->device_memory.template GetPointer<u8>(op_cpu_addr + 8);
        auto& shadow = Tegra::Nx2MirrorShadow::Get();
        if (op_pointer == nullptr) {
            // Unmapped since the report: nothing to write.
        } else if (op_mirrored && shadow.Diverts(op_cpu_addr)) {
            u32 guest;
            std::memcpy(&guest, op_pointer, sizeof(guest));
            shadow.Set(op_cpu_addr, static_cast<u32>(query_base->value), guest);
        } else if (True(query_base->flags & QueryFlagBits::HasTimestamp)) {
            u64 timestamp = impl->gpu.GetTicks();
            if (op_pointer_timestamp != nullptr) {
                std::memcpy(op_pointer_timestamp, &timestamp, sizeof(timestamp));
            }
            std::memcpy(op_pointer, &query_base->value, sizeof(query_base->value));
        } else {
            u32 value = static_cast<u32>(query_base->value);
            std::memcpy(op_pointer, &value, sizeof(value));
        }
        if (!op_mirrored && op_counter_type == QueryType::Payload) {
            shadow.NoteDirectRelease(op_cpu_addr, op_addr);
        }
        Tegra::Nx2SemaphoreWaiters::Get().OnWrite(op_cpu_addr, static_cast<u32>(query_base->value));
        if (const u64 trace = QueryTrace::Sample(QueryTrace::Event::Write)) {
            const bool wide = True(query_base->flags & QueryFlagBits::HasTimestamp);
            LOG_INFO(HW_GPU,
                     "DKB_QUERY write n={} path=completion as={} gpu={:#x} device={:#x} type={} "
                     "bytes={} value={:#x} flags={:#x}",
                     trace, asid, op_addr, op_cpu_addr, static_cast<u32>(op_counter_type),
                     wide ? 8 : 4, wide ? query_base->value : static_cast<u32>(query_base->value),
                     static_cast<u32>(query_base->flags));
        }
        if (!op.synced) {
            impl->pending_unregister.push_back(op_location);
        }
    };
    static_assert(sizeof(operation_body) <= 48,
                  "the report operation must fit MSVC's std::function storage");
    std::function<void()> operation(operation_body);
    if (!is_synced) {
        // Set BEFORE SignalFence/SyncOperation because SignalFence invokes CommitAsyncFlushes()
        // synchronously on this thread.
        impl->pending_fence_has_reports = true;
    }
    if (is_fence) {
        VideoCommon::ReportSlots::Issue(cpu_addr);
        VideoCore::g_signaling_query_report_fence = !is_synced;
        impl->rasterizer.SignalFence(std::move(operation));
        VideoCore::g_signaling_query_report_fence = false;
        if (is_synced) {
            streamer->FreeWithSync(new_query_id);
            return;
        }
    } else {
        VideoCommon::ReportSlots::Issue(cpu_addr);
        impl->rasterizer.SyncOperation(std::move(operation));
    }
    auto [cont_addr, base] = gen_caching_indexing(cpu_addr);
    {
        std::scoped_lock lock(cache_mutex);
        auto it1 = cached_queries.try_emplace(cont_addr);
        page_filter.Mark(cpu_addr, 16);
        auto& sub_container = it1.first->second;
        auto it_current = sub_container.queries.find(base);
        if (it_current == sub_container.queries.end()) {
            sub_container.InsertOrAssign(base, query_location);
            return;
        }
        auto* old_query = impl->ObtainQuery(it_current->second);
        old_query->flags |= QueryFlagBits::IsRewritten;
        sub_container.InsertOrAssign(base, query_location);
    }
}

template <typename Traits>
void QueryCacheBase<Traits>::WriteImmediate(GPUVAddr addr, DAddr cpu_addr, u32 payload,
                                            bool has_timestamp, bool mirrored) {
    const u64 report_size = has_timestamp ? 16 : 4;
    FinishReads(cpu_addr, report_size);
    if (Tegra::Nx2MayBeGpuWritten(cpu_addr, report_size)) [[unlikely]] {
        impl->rasterizer.DiscardPendingBufferDownloads(cpu_addr, report_size);
    }
    u8* const pointer = impl->device_memory.template GetPointer<u8>(cpu_addr);
    auto& shadow = Tegra::Nx2MirrorShadow::Get();
    if (pointer == nullptr) {
        // Unmapped: nothing to write.
    } else if (mirrored && shadow.Diverts(cpu_addr)) {
        u32 guest;
        std::memcpy(&guest, pointer, sizeof(guest));
        shadow.Set(cpu_addr, payload, guest);
    } else if (has_timestamp) {
        const u64 timestamp = impl->gpu.GetTicks();
        const u64 value = static_cast<u64>(payload);
        if (u8* const pointer_timestamp =
                impl->device_memory.template GetPointer<u8>(cpu_addr + 8)) {
            std::memcpy(pointer_timestamp, &timestamp, sizeof(timestamp));
        }
        std::memcpy(pointer, &value, sizeof(value));
    } else {
        std::memcpy(pointer, &payload, sizeof(payload));
    }
    if (!mirrored) {
        shadow.NoteDirectRelease(cpu_addr, addr);
    }
    Tegra::Nx2SemaphoreWaiters::Get().OnWrite(cpu_addr, payload);
    if (const u64 trace = QueryTrace::Sample(QueryTrace::Event::Write)) {
        LOG_INFO(HW_GPU,
                 "DKB_QUERY write n={} path=immediate gpu={:#x} device={:#x} type={} bytes={} "
                 "value={:#x}",
                 trace, addr, cpu_addr, static_cast<u32>(QueryType::Payload), has_timestamp ? 8 : 4,
                 payload);
    }
}

template <typename Traits>
void QueryCacheBase<Traits>::AddPayloadSync(DAddr address, u64 value, u64 size) {
    VideoCommon::GpuSplit::RenderOwned("QueryCache::AddPayloadSync");
    constexpr size_t payload_id = static_cast<size_t>(QueryType::Payload);
    impl->streamers[payload_id]->AddSyncValue(address, value, size);
    impl->pending_sync_mask.fetch_or(u64{1} << payload_id, std::memory_order_release);
}

template <typename Traits>
void QueryCacheBase<Traits>::UnregisterPending() {
    if (impl->pending_unregister.empty()) [[likely]] {
        return;
    }
    const auto gen_caching_indexing = [](VAddr cur_addr) {
        return std::make_pair<u64, u32>(cur_addr >> Core::DEVICE_PAGEBITS,
                                        static_cast<u32>(cur_addr & Core::DEVICE_PAGEMASK));
    };
    // The fencing thread runs this for every fence's reports while the GPU thread registers and
    // builds new ones: the queries leave the cache under its lock, then each streamer frees its
    // batch under its own lock once, instead of a streamer lock per query inside the cache's.
    auto& freed = impl->unregister_scratch;
    u64 freed_mask = 0;
    {
        std::scoped_lock lock(cache_mutex);
        for (QueryLocation loc : impl->pending_unregister) {
            const auto [streamer_id, query_id] = loc.unpack();
            auto* streamer = impl->streamers[streamer_id];
            if (!streamer) [[unlikely]] {
                continue;
            }
            auto* query = streamer->GetQuery(query_id);
            auto [cont_addr, base] = gen_caching_indexing(query->guest_address);
            if (auto it1 = cached_queries.find(cont_addr); it1 != cached_queries.end()) {
                auto& page = it1->second;
                if (auto it2 = page.queries.find(base);
                    it2 != page.queries.end() && it2->second.raw == loc.raw) {
                    page.Erase(it2);
                }
            }
            freed[streamer_id].push_back(query_id);
            freed_mask |= u64{1} << streamer_id;
        }
    }
    impl->pending_unregister.clear();
    while (freed_mask != 0) {
        const size_t streamer_id = static_cast<size_t>(std::countr_zero(freed_mask));
        freed_mask &= freed_mask - 1;
        impl->streamers[streamer_id]->FreeMany(freed[streamer_id]);
        freed[streamer_id].clear();
    }
}

template <typename Traits>
bool QueryCacheBase<Traits>::HasPendingSync() const {
    return impl->pending_sync_mask.load(std::memory_order_acquire) != 0;
}

template <typename Traits>
void QueryCacheBase<Traits>::NotifyWFI() {
    VideoCommon::GpuSplit::RenderOwned("QueryCache::NotifyWFI");
    if constexpr (requires { impl->runtime.ClearDeferredQueryWfi(); }) {
        impl->runtime.ClearDeferredQueryWfi();
    }
    u64 pending_mask = impl->pending_sync_mask.load(std::memory_order_acquire);
    if (pending_mask == 0) [[likely]] {
        return;
    }
    // Fast path: when only Payload and/or ZPassPixelCount64 have pending syncs, check with a
    // single buffer_cache.mutex acquisition whether any pending sync targets a registered buffer.
    // Drop unregistered ones without ending the render pass or recording empty transfer barriers.
    constexpr u64 payload_bit = 1ULL << static_cast<u64>(QueryType::Payload);
    constexpr u64 samples_bit = 1ULL << static_cast<u64>(QueryType::ZPassPixelCount64);
    if constexpr (requires {
                      impl->runtime.TryPruneUnregisteredSyncs(
                          false, std::span<const SyncValuesStruct>{}, false);
                  }) {
        if ((pending_mask & (payload_bit | samples_bit)) != 0) {
            auto* guest_streamer = (pending_mask & payload_bit) != 0
                                       ? static_cast<GuestStreamer<Traits>*>(
                                             impl->streamers[static_cast<size_t>(QueryType::Payload)])
                                       : nullptr;
            const std::span<const SyncValuesStruct> guest_values =
                guest_streamer ? guest_streamer->CollectPendingSyncValues()
                               : std::span<const SyncValuesStruct>{};
            const u64 pruned = impl->runtime.TryPruneUnregisteredSyncs(
                guest_streamer != nullptr, guest_values, (pending_mask & samples_bit) != 0);
            if (guest_streamer) {
                if ((pruned & payload_bit) != 0) {
                    guest_streamer->ClearPrunedPendingSync();
                } else {
                    guest_streamer->ClearSyncValuesScratch();
                }
            }
            if (pruned != 0) {
                pending_mask &= ~pruned;
                impl->pending_sync_mask.store(pending_mask, std::memory_order_release);
                if (pending_mask == 0) {
                    return;
                }
            }
        }
    } else if constexpr (requires {
                             impl->runtime.HasRegisteredGuestSync(
                                 std::span<const SyncValuesStruct>{});
                         }) {
        if (pending_mask == payload_bit) {
            auto* guest_streamer = static_cast<GuestStreamer<Traits>*>(
                impl->streamers[static_cast<size_t>(QueryType::Payload)]);
            if (guest_streamer && guest_streamer->PruneIfUnregistered()) {
                impl->pending_sync_mask.store(0, std::memory_order_release);
                return;
            }
        }
    }

    impl->ForEachStreamer([](StreamerInterface* streamer) { streamer->PresyncWrites(); });
    impl->runtime.Barriers(true);
    impl->ForEachStreamer([](StreamerInterface* streamer) { streamer->SyncWrites(); });
    impl->runtime.Barriers(false);

    u64 still_pending = 0;
    impl->ForEachStreamer([&still_pending](StreamerInterface* streamer) {
        if (streamer->HasPendingSync()) {
            still_pending |= u64{1} << streamer->GetId();
        }
    });
    impl->pending_sync_mask.store(still_pending, std::memory_order_release);
}

template <typename Traits>
void QueryCacheBase<Traits>::NotifySegment(bool resume) {
    VideoCommon::GpuSplit::RenderOwned("QueryCache::NotifySegment");
    if (resume) {
        impl->runtime.ResumeHostConditionalRendering();
    } else {
        impl->runtime.PauseHostConditionalRendering();
    }
}

template <typename Traits>
void QueryCacheBase<Traits>::EndHostConditionalRendering() {
    VideoCommon::GpuSplit::RenderOwned("QueryCache::EndHostConditionalRendering");
    impl->runtime.EndHostConditionalRendering();
}

template <typename Traits>
bool QueryCacheBase<Traits>::AccelerateHostConditionalRendering() {
    VideoCommon::GpuSplit::RenderOwned("QueryCache::AccelerateHostConditionalRendering");
    bool qc_dirty = false;
    const auto gen_lookup = [this, &qc_dirty](GPUVAddr address) -> std::pair<VideoCommon::LookupData, u32> {
        auto cpu_addr_opt = gpu_memory->GpuToCpuAddress(address);
        if (!cpu_addr_opt) [[unlikely]] {
            return {VideoCommon::LookupData{
                        .address = 0,
                        .found_query = nullptr,
                    },
                    ~0U};
        }
        VAddr cpu_addr = *cpu_addr_opt;
        std::scoped_lock lock(cache_mutex);
        auto it1 = cached_queries.find(cpu_addr >> Core::DEVICE_PAGEBITS);
        if (it1 == cached_queries.end()) {
            return {VideoCommon::LookupData{
                        .address = cpu_addr,
                        .found_query = nullptr,
                    },
                    ~0U};
        }
        auto& sub_container = it1->second.queries;
        auto it_current = sub_container.find(cpu_addr & Core::DEVICE_PAGEMASK);

        if (it_current == sub_container.end()) {
            auto it_current_2 = sub_container.find((cpu_addr & Core::DEVICE_PAGEMASK) + 4);
            if (it_current_2 == sub_container.end()) {
                return {VideoCommon::LookupData{
                            .address = cpu_addr,
                            .found_query = nullptr,
                        },
                        ~0U};
            }
            it_current = it_current_2;
        }
        auto* query = impl->ObtainQuery(it_current->second);
        qc_dirty |= True(query->flags & QueryFlagBits::IsHostManaged) &&
                    False(query->flags & QueryFlagBits::IsGuestSynced);
        return {VideoCommon::LookupData{
                    .address = cpu_addr,
                    .found_query = query,
                },
                it_current->second.stream_id.Value()};
    };

    const auto ensure_hcr_synced = [this](VideoCommon::LookupData& obj, u32 stream_id) {
        if constexpr (requires { impl->runtime.SyncSingleHostQueryForHcr(obj.found_query); }) {
            if (stream_id == static_cast<u32>(QueryType::ZPassPixelCount64) &&
                obj.found_query != nullptr &&
                True(obj.found_query->flags & QueryFlagBits::IsHostManaged) &&
                False(obj.found_query->flags & QueryFlagBits::IsHostSynced) &&
                False(obj.found_query->flags & QueryFlagBits::IsGuestSynced)) {
                impl->runtime.SyncSingleHostQueryForHcr(obj.found_query);
            }
        }
    };

    auto& regs = maxwell3d->regs;
    if (regs.render_enable_override != Maxwell::Regs::RenderEnable::Override::UseRenderEnable) {
        impl->runtime.EndHostConditionalRendering();
        return false;
    }
    const ComparisonMode mode = static_cast<ComparisonMode>(regs.render_enable.mode);
    const GPUVAddr address = regs.render_enable.Address();
    switch (mode) {
    case ComparisonMode::True:
        impl->runtime.EndHostConditionalRendering();
        return false;
    case ComparisonMode::False:
        impl->runtime.EndHostConditionalRendering();
        return false;
    case ComparisonMode::Conditional: {
        if constexpr (requires { impl->runtime.MarkHcrUsed(); }) {
            impl->runtime.MarkHcrUsed();
        }
        if (HasPendingSync()) {
            NotifyWFI();
        }
        auto [object_1, stream_1] = gen_lookup(address);
        ensure_hcr_synced(object_1, stream_1);
        return impl->runtime.HostConditionalRenderingCompareValue(object_1, qc_dirty);
    }
    case ComparisonMode::IfEqual: {
        if constexpr (requires { impl->runtime.MarkHcrUsed(); }) {
            impl->runtime.MarkHcrUsed();
        }
        if (HasPendingSync()) {
            NotifyWFI();
        }
        auto [object_1, stream_1] = gen_lookup(address);
        auto [object_2, stream_2] = gen_lookup(address + 16);
        ensure_hcr_synced(object_1, stream_1);
        ensure_hcr_synced(object_2, stream_2);
        return impl->runtime.HostConditionalRenderingCompareValues(object_1, object_2, qc_dirty,
                                                                   true);
    }
    case ComparisonMode::IfNotEqual: {
        if constexpr (requires { impl->runtime.MarkHcrUsed(); }) {
            impl->runtime.MarkHcrUsed();
        }
        if (HasPendingSync()) {
            NotifyWFI();
        }
        auto [object_1, stream_1] = gen_lookup(address);
        auto [object_2, stream_2] = gen_lookup(address + 16);
        ensure_hcr_synced(object_1, stream_1);
        ensure_hcr_synced(object_2, stream_2);
        return impl->runtime.HostConditionalRenderingCompareValues(object_1, object_2, qc_dirty,
                                                                   false);
    }
    default:
        return false;
    }
}

// Async downloads
template <typename Traits>
void QueryCacheBase<Traits>::CommitAsyncFlushes() {
    VideoCommon::GpuSplit::RenderOwned("QueryCache::CommitAsyncFlushes");
    // Drop unregistered Payload and ZPassPixelCount64 syncs before deciding whether to defer an
    // in-pass WFI or run full GPU sync barriers.
    constexpr u64 payload_bit = 1ULL << static_cast<u64>(QueryType::Payload);
    constexpr u64 samples_bit = 1ULL << static_cast<u64>(QueryType::ZPassPixelCount64);
    if constexpr (requires {
                      impl->runtime.TryPruneUnregisteredSyncs(
                          false, std::span<const SyncValuesStruct>{}, false);
                  }) {
        u64 pending_mask = impl->pending_sync_mask.load(std::memory_order_acquire);
        if ((pending_mask & (payload_bit | samples_bit)) != 0) {
            auto* guest_streamer = (pending_mask & payload_bit) != 0
                                       ? static_cast<GuestStreamer<Traits>*>(
                                             impl->streamers[static_cast<size_t>(QueryType::Payload)])
                                       : nullptr;
            const std::span<const SyncValuesStruct> guest_values =
                guest_streamer ? guest_streamer->CollectPendingSyncValues()
                               : std::span<const SyncValuesStruct>{};
            const u64 pruned = impl->runtime.TryPruneUnregisteredSyncs(
                guest_streamer != nullptr, guest_values, (pending_mask & samples_bit) != 0);
            if (guest_streamer) {
                if ((pruned & payload_bit) != 0) {
                    guest_streamer->ClearPrunedPendingSync();
                } else {
                    guest_streamer->ClearSyncValuesScratch();
                }
            }
            if (pruned != 0) {
                pending_mask &= ~pruned;
                impl->pending_sync_mask.store(pending_mask, std::memory_order_release);
            }
        }
    } else if constexpr (requires {
                             impl->runtime.HasRegisteredGuestSync(
                                 std::span<const SyncValuesStruct>{});
                         }) {
        if (impl->pending_sync_mask.load(std::memory_order_acquire) == payload_bit) {
            auto* guest_streamer = static_cast<GuestStreamer<Traits>*>(
                impl->streamers[static_cast<size_t>(QueryType::Payload)]);
            if (guest_streamer && guest_streamer->PruneIfUnregistered()) {
                impl->pending_sync_mask.store(0, std::memory_order_release);
            }
        }
    }
    // Make sure to have the results synced in Host. When no host counter queries are being
    // flushed (only GuestStreamer payload writes are pending), deferring an in-render-pass sync
    // avoids breaking the active Vulkan render pass for a payload fence.
    bool deferred = false;
    if constexpr (requires { impl->runtime.TryDeferWfiInRenderPass(); }) {
        if (!HasUncommittedFlushes() && HasPendingSync() &&
            impl->runtime.TryDeferWfiInRenderPass()) {
            deferred = true;
        }
    }
    if (!deferred) {
        NotifyWFI();
    }

    u64 mask{};
    {
        std::scoped_lock lk(impl->flush_guard);
        impl->ForEachStreamer([&mask](StreamerInterface* streamer) {
            if (streamer->HasUnsyncedQueries()) {
                mask |= 1ULL << streamer->GetId();
            }
        });
        impl->flushes_pending.push_back(mask);
    }
    if (std::exchange(impl->pending_fence_has_reports, false)) {
        std::function<void()> func([this] { UnregisterPending(); });
        impl->rasterizer.SyncOperation(std::move(func));
    }
    if (mask == 0) {
        if (impl->unsynced_queries_mask.load(std::memory_order_relaxed) != 0) {
            impl->unsynced_queries_mask.store(0, std::memory_order_release);
        }
        return;
    }
    const u64 pushed_mask = mask;
    u64 ran_mask = ~mask;
    while (mask) {
        impl->ForEachStreamerIn(mask, [&mask, &ran_mask](StreamerInterface* streamer) {
            u64 dep_mask = streamer->GetDependentMask();
            if ((dep_mask & ~ran_mask) != 0) {
                return;
            }
            u64 index = streamer->GetId();
            ran_mask |= (1ULL << index);
            mask &= ~(1ULL << index);
            streamer->PushUnsyncedQueries();
        });
    }
    u64 still_unsynced = 0;
    impl->ForEachStreamerIn(pushed_mask, [&still_unsynced](StreamerInterface* streamer) {
        if (streamer->HasUnsyncedQueries()) {
            still_unsynced |= u64{1} << streamer->GetId();
        }
    });
    impl->unsynced_queries_mask.store(still_unsynced, std::memory_order_release);
}

template <typename Traits>
bool QueryCacheBase<Traits>::HasUncommittedFlushes() const {
    return impl->unsynced_queries_mask.load(std::memory_order_acquire) != 0;
}

template <typename Traits>
bool QueryCacheBase<Traits>::HasPendingFenceWork() const {
    return (impl->unsynced_queries_mask.load(std::memory_order_acquire) |
            impl->pending_sync_mask.load(std::memory_order_acquire)) != 0;
}

template <typename Traits>
bool QueryCacheBase<Traits>::ShouldWaitAsyncFlushes() {
    std::scoped_lock lk(impl->flush_guard);
    return !impl->flushes_pending.empty() && impl->flushes_pending.front() != 0ULL;
}

template <typename Traits>
void QueryCacheBase<Traits>::PopAsyncFlushes() {
    u64 mask;
    {
        std::scoped_lock lk(impl->flush_guard);
        mask = impl->flushes_pending.front();
        impl->flushes_pending.pop_front();
    }
    if (mask == 0) {
        return;
    }
    u64 ran_mask = ~mask;
    while (mask) {
        impl->ForEachStreamerIn(mask, [&mask, &ran_mask](StreamerInterface* streamer) {
            u64 dep_mask = streamer->GetDependenceMask();
            if ((dep_mask & ~ran_mask) != 0) {
                return;
            }
            u64 index = streamer->GetId();
            ran_mask |= (1ULL << index);
            mask &= ~(1ULL << index);
            streamer->PopUnsyncedQueries();
        });
    }
}

// Invalidation

template <typename Traits>
void QueryCacheBase<Traits>::InvalidateQuery(QueryCacheBase<Traits>::QueryLocation location) {
    auto* query_base = impl->ObtainQuery(location);
    if (!query_base) {
        return;
    }
    query_base->flags |= QueryFlagBits::IsInvalidated;
}

template <typename Traits>
bool QueryCacheBase<Traits>::IsQueryDirty(QueryCacheBase<Traits>::QueryLocation location) {
    auto* query_base = impl->ObtainQuery(location);
    if (!query_base) {
        return false;
    }
    return True(query_base->flags & QueryFlagBits::IsHostManaged) &&
           False(query_base->flags & QueryFlagBits::IsGuestSynced);
}

template <typename Traits>
bool QueryCacheBase<Traits>::SemiFlushQueryDirty(QueryCacheBase<Traits>::QueryLocation location) {
    auto* query_base = impl->ObtainQuery(location);
    if (!query_base) {
        return false;
    }
    if (True(query_base->flags & QueryFlagBits::IsFinalValueSynced) &&
        False(query_base->flags & QueryFlagBits::IsGuestSynced)) {
        FinishReads(query_base->guest_address,
                    True(query_base->flags & QueryFlagBits::HasTimestamp) ? 8 : 4);
        auto* ptr = impl->device_memory.template GetPointer<u8>(query_base->guest_address);
        if (True(query_base->flags & QueryFlagBits::HasTimestamp)) {
            std::memcpy(ptr, &query_base->value, sizeof(query_base->value));
        } else {
            u32 value_l = static_cast<u32>(query_base->value);
            std::memcpy(ptr, &value_l, sizeof(value_l));
        }
        if (const u64 trace = QueryTrace::Sample(QueryTrace::Event::Write)) {
            const bool wide = True(query_base->flags & QueryFlagBits::HasTimestamp);
            LOG_INFO(HW_GPU,
                     "DKB_QUERY write n={} path=semi-flush device={:#x} stream={} slot={} "
                     "bytes={} value={:#x} flags={:#x}",
                     trace, query_base->guest_address, location.stream_id.Value(),
                     location.query_id.Value(), wide ? 8 : 4,
                     wide ? query_base->value : static_cast<u32>(query_base->value),
                     static_cast<u32>(query_base->flags));
        }
        return false;
    }
    return True(query_base->flags & QueryFlagBits::IsHostManaged) &&
           False(query_base->flags & QueryFlagBits::IsGuestSynced);
}

template <typename Traits>
void QueryCacheBase<Traits>::FinishReads(DAddr address, size_t size) {
    // SemiFlushQueryDirty asks with cache_mutex held, which no holder of the buffer cache's lock
    // takes.
    if (VideoCore::ReadDownloadsMayCover(address, size)) {
        if (VideoCore::ReadCheckWrites::Enabled()) {
            VideoCore::ReadCheckWrites::Note(address, size, "a query result");
        }
        impl->rasterizer.FinishRead(address, size);
    }
}

template <typename Traits>
void QueryCacheBase<Traits>::RequestGuestHostSync() {
    impl->rasterizer.ReleaseFences();
}

} // namespace VideoCommon
