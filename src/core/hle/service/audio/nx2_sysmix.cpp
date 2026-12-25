// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <string>

#include "audio_core/sink/silent_input_stream.h"
#include "audio_core/sink/sink.h"
#include "audio_core/sink/sink_stream.h"
#include "common/cpu_features.h"
#include "common/logging.h"
#if defined(ARCHITECTURE_x86_64)
#include <immintrin.h>
#endif
#include "core/core.h"
#include "core/core_timing.h"
#include "core/hle/kernel/k_event.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/service/audio/errors.h"
#include "core/hle/service/audio/nx2_sysmix.h"
#include "core/hle/service/kernel_helpers.h"
#include "core/memory.h"

namespace Service::Audio {
namespace {
constexpr u64 ReadOffset = 0x44;
constexpr u64 WriteOffset = 0x1004;
constexpr u64 PayloadOffset = 0x1040;
constexpr u32 BlockFrames = 240;
constexpr u32 MaxChannels = 6;

bool SysmixAudioStatsEnabled() {
    static const bool enabled = [] {
        const char* const v = std::getenv("EDEN_NX2_AUDIO_STATS");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}

u64 AlignUp(u64 value, u64 alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

void ConvertF32ToS16Scalar(const u8* src, s16* dst, u32 count, f32 scale) noexcept {
    for (u32 i = 0; i < count; ++i) {
        u32 bits;
        std::memcpy(&bits, src + i * sizeof(f32), sizeof(f32));
        const f32 v = ((bits & 0x7F800000U) != 0x7F800000U) ? std::bit_cast<f32>(bits) : 0.0f;
        const f32 scaled = v * scale;
        f32 clamped = scaled > -32768.0f ? scaled : -32768.0f;
        clamped = clamped < 32767.0f ? clamped : 32767.0f;
        dst[i] = static_cast<s16>(static_cast<s32>(clamped));
    }
}

#if defined(ARCHITECTURE_x86_64)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2")))
#endif
void ConvertF32ToS16Avx2(const u8* src, s16* dst, u32 count, f32 scale) noexcept {
    const __m256 v_scale = _mm256_set1_ps(scale);
    const __m256 v_min = _mm256_set1_ps(-32768.0f);
    const __m256 v_max = _mm256_set1_ps(32767.0f);
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);

    u32 i = 0;
    for (; i + 16 <= count; i += 16) {
        const __m256 f0 = _mm256_loadu_ps(reinterpret_cast<const float*>(src + i * sizeof(f32)));
        const __m256 f1 =
            _mm256_loadu_ps(reinterpret_cast<const float*>(src + (i + 8) * sizeof(f32)));

        const __m256i non_finite0 =
            _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(f0), exp_mask), exp_mask);
        const __m256i non_finite1 =
            _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(f1), exp_mask), exp_mask);

        const __m256 fin0 = _mm256_andnot_ps(_mm256_castsi256_ps(non_finite0), f0);
        const __m256 fin1 = _mm256_andnot_ps(_mm256_castsi256_ps(non_finite1), f1);

        const __m256 c0 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(fin0, v_scale), v_min), v_max);
        const __m256 c1 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(fin1, v_scale), v_min), v_max);

        const __m256i i0 = _mm256_cvttps_epi32(c0);
        const __m256i i1 = _mm256_cvttps_epi32(c1);

        const __m256i packed = _mm256_packs_epi32(i0, i1);
        const __m256i ordered = _mm256_permute4x64_epi64(packed, 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), ordered);
    }

    if (i < count) {
        ConvertF32ToS16Scalar(src + i * sizeof(f32), dst + i, count - i, scale);
    }
}
#endif
} // namespace

struct SysmixOutput::Impl {
    Impl(Core::System& system_, Kernel::KProcess& process_, AudioCore::Sink::Sink& sink_, u32 id_,
         u64 buffer_, u64 size_, u32 creation_flags_, bool input_)
        : system{system_}, process{system.Kernel(), &process_}, sink{sink_},
          context{system, "sysmix"}, id{id_}, buffer{buffer_}, size{size_},
          creation_flags{creation_flags_}, input_stream{input_} {
        state_event = context.CreateEvent("sysmix state");
        data_event = context.CreateEvent("sysmix data");
    }

    ~Impl() {
        Close();
        context.CloseEvent(data_event);
        context.CloseEvent(state_event);
    }

    void Close() {
        std::scoped_lock lock{mutex};
        open = false;
        engaged = false;
        data_mode = 0;
        ReleaseHost();
        if (state_event) {
            state_event->Signal(system.Kernel());
        }
    }

    void ReleaseHost() {
        if (host == silent_input.get()) {
            silent_input.reset();
        } else {
            sink.CloseStream(host);
        }
        host = nullptr;
    }

    /// Replace a host microphone that failed to open or start with silence the guest can capture.
    void UseSilentInput(u32 guest_channels) {
        LOG_WARNING(Service_Audio,
                    "sysmix stream {}: host microphone unavailable, capturing silence", id);
        ReleaseHost();
        silent_input = std::make_unique<AudioCore::Sink::SilentInputStream>(system, guest_channels);
        host = silent_input.get();
    }

    /// Stop admission and notify the guest after invalid memory or a fatal host-stream failure.
    Result Fault(Result result = ResultInvalidAddressInfo) {
        faulted = true;
        engaged = false;
        ++counters.faults;
        if (host) {
            host->MarkFaulted();
        }
        state_event->Signal(system.Kernel());
        LOG_ERROR(Service_Audio, "sysmix stream {} fault {:#x}: copied={} accepted={} blocks={}",
                  id, result.raw, counters.copied_frames, counters.accepted_frames,
                  counters.admitted_blocks);
        return result;
    }

    /// Read valid ring cursors and verify that the guest has not changed our owned cursor.
    bool ReadOccupancy(u32& read, u32& write, u32& filled) {
        auto& memory = process->GetMemory();
        if (!memory.Read32Acquire(buffer + ReadOffset, read) ||
            !memory.Read32Acquire(buffer + WriteOffset, write) ||
            (input_stream ? write : read) != consumer || read >= slots || write >= slots) {
            return false;
        }
        filled = static_cast<u32>((u64{write} + slots - read) % slots);
        return true;
    }

    /// Signal when captured input or free output space reaches the notification threshold.
    void Notify(u32 filled) {
        const auto available = input_stream ? filled : slots - 1 - filled;
        if (data_mode == 2 && available >= static_cast<u32>(threshold)) {
            data_event->Signal(system.Kernel());
        }
    }

    // emu_us is the guest clock; the wall clock is the timestamp every log line carries.
    // Comparing their deltas over consecutive windows shows whether emulated time runs at the
    // host's rate (48000 frames of output per second of wall time).
    void LogStatus(u32 filled) {
        const u64 emu_us = static_cast<u64>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                system.CoreTiming().GetGlobalTimeNs())
                .count());
        LOG_INFO(Service_Audio,
                 "sysmix stream {} output: copied={} accepted={} nonzero={} blocks={} full={} "
                 "queued={} retried={} padded={} deferred={} filled={} emu_us={}",
                 id, counters.copied_frames, counters.accepted_frames, counters.nonzero_frames,
                 counters.admitted_blocks, counters.backpressure,
                 host ? host->GetQueueSize() : 0, counters.retried_frames, counters.padded_frames,
                 counters.deferred, filled, emu_us);
    }

    Core::System& system;
    Kernel::KScopedAutoObject<Kernel::KProcess> process;
    AudioCore::Sink::Sink& sink;
    KernelHelpers::ServiceContext context;
    Kernel::KEvent* state_event{};
    Kernel::KEvent* data_event{};
    AudioCore::Sink::SinkStream* host{};
    std::unique_ptr<AudioCore::Sink::SinkStream> silent_input;
    mutable std::mutex mutex;
    u32 id;
    u64 buffer;
    u64 size;
    u32 creation_flags;
    bool input_stream;
    u32 channels{2};
    AudioCore::SampleFormat format{};
    u32 frame_bytes{};
    u32 slots{};
    u32 consumer{};
    u32 data_mode{};
    s32 threshold{};
    f32 gain{1.0f};
    bool open{};
    bool engaged{};
    bool faulted{};
    alignas(32) std::array<u8, BlockFrames * MaxChannels * sizeof(f32)> input{};
    alignas(32) std::array<s16, BlockFrames * MaxChannels> output{};
    SysmixOutputCounters counters{};
    struct WindowStats {
        u32 min_filled{UINT32_MAX};
        u32 max_filled{};
        u64 purges{};
        u64 purge_frames{};
        u64 purge_fails{};
        u64 gain_fails{};
        u64 notif_fails{};
        u64 unsupported_cmds{};
        u64 prev_padded{};
        u64 prev_deferred{};
        u64 prev_retried{};
        u64 prev_backpressure{};
    } stats{};

    void NoteFilled(u32 filled) {
        if (!SysmixAudioStatsEnabled()) {
            return;
        }
        stats.min_filled = (std::min)(stats.min_filled, filled);
        stats.max_filled = (std::max)(stats.max_filled, filled);
    }

    void MaybeLogWindowStats() {
        if (!SysmixAudioStatsEnabled() || counters.ticks == 0 || counters.ticks % 3000 != 0) {
            return;
        }
        const u64 d_pad = counters.padded_frames - stats.prev_padded;
        const u64 d_def = counters.deferred - stats.prev_deferred;
        const u64 d_ret = counters.retried_frames - stats.prev_retried;
        const u64 d_bp = counters.backpressure - stats.prev_backpressure;
        LOG_INFO(Service_Audio,
                 "Nx2AudioStats sysmix stream={} (15.0 s): filled(min={} max={}/cap={}) "
                 "delta(padded={} deferred={} retried={} full={}) purges={}(frames={} fail={}) "
                 "gain_fail={} notif_fail={} unsupported={}",
                 id, stats.min_filled == UINT32_MAX ? 0U : stats.min_filled, stats.max_filled,
                 slots > 0 ? slots - 1 : 0U, d_pad, d_def, d_ret, d_bp, stats.purges,
                 stats.purge_frames, stats.purge_fails, stats.gain_fails, stats.notif_fails,
                 stats.unsupported_cmds);
        stats.min_filled = UINT32_MAX;
        stats.max_filled = 0;
        stats.purges = 0;
        stats.purge_frames = 0;
        stats.purge_fails = 0;
        stats.gain_fails = 0;
        stats.notif_fails = 0;
        stats.unsupported_cmds = 0;
        stats.prev_padded = counters.padded_frames;
        stats.prev_deferred = counters.deferred;
        stats.prev_retried = counters.retried_frames;
        stats.prev_backpressure = counters.backpressure;
    }
};

SysmixOutput::SysmixOutput(Core::System& system, Kernel::KProcess& process,
                           AudioCore::Sink::Sink& sink, u32 id, u64 buffer, u64 size,
                           u32 creation_flags, bool input)
    : impl{std::make_unique<Impl>(system, process, sink, id, buffer, size, creation_flags, input)} {
}

SysmixOutput::~SysmixOutput() = default;

/// Validate direction-specific creation flags and an aligned, mapped guest ring allocation.
Result SysmixOutput::ValidateRegion(Kernel::KProcess& process, u64 buffer, u64 size,
                                    u32 creation_flags, bool input) {
    R_UNLESS(creation_flags == (input ? 2U : 0x24U), ResultNotSupported);
    R_UNLESS(buffer != 0 && (buffer & 0xfff) == 0 && (size & 0xfff) == 0 && size >= 0x2000 &&
                 size <= std::numeric_limits<u64>::max() - buffer &&
                 process.GetMemory().IsValidVirtualAddressRange(buffer, size),
             ResultInvalidAddressInfo);
    R_SUCCEED();
}

/// Accept 48 kHz S16 or F32 output in stereo or 5.1; the host sink mixes 5.1 to its channels.
bool SysmixOutput::IsFormatSupported(u32 sample_type, u32 channels, u32 rate) {
    return (sample_type == static_cast<u32>(AudioCore::SampleFormat::PcmInt16) ||
            sample_type == static_cast<u32>(AudioCore::SampleFormat::PcmFloat)) &&
           (channels == 2 || channels == MaxChannels) && rate == 48000;
}

/// Accept 48 kHz S16 or F32 microphone capture with one or two guest channels.
bool SysmixOutput::IsInputFormatSupported(u32 sample_type, u32 channels, u32 rate) {
    return (channels == 1 || channels == 2) && IsFormatSupported(sample_type, 2, rate);
}

bool SysmixOutput::IsInput() const {
    return impl->input_stream;
}

/// Validate the ring layout and open the host stream, leaving it disengaged until requested.
Result SysmixOutput::Open(u32 sample_type, u32 channels, u32 rate, u32 frames, u32 prefill,
                          u32 flags) {
    auto& p = *impl;
    std::scoped_lock lock{p.mutex};
    R_UNLESS(!p.open, ResultOperationFailed);
    R_UNLESS((p.input_stream ? IsInputFormatSupported(sample_type, channels, rate)
                             : IsFormatSupported(sample_type, channels, rate)) &&
                 prefill == 0 && flags == 0,
             ResultNotSupported);
    R_UNLESS(frames > 0 && frames < static_cast<u32>(std::numeric_limits<s32>::max()),
             ResultInvalidArgument);
    R_TRY(ValidateRegion(*p.process, p.buffer, p.size, p.creation_flags, p.input_stream));
    const u64 slots = u64{frames} + 1;
    const auto format = static_cast<AudioCore::SampleFormat>(sample_type);
    const u32 frame_bytes =
        channels * (format == AudioCore::SampleFormat::PcmInt16 ? sizeof(s16) : sizeof(f32));
    const u64 timestamp_bytes = p.input_stream ? 0 : std::min<u64>(16, slots) * 8;
    const u64 minimum = AlignUp(0x1000 + AlignUp(0x40 + timestamp_bytes, 64) +
                                    AlignUp(slots * frame_bytes, 64),
                                0x1000);
    R_UNLESS(p.size >= minimum && PayloadOffset + slots * frame_bytes <= p.size,
             ResultInsufficientBuffer);
    R_UNLESS(p.state_event && p.data_event, ResultOutOfSessions);
    u32 read{}, write{};
    auto& memory = p.process->GetMemory();
    R_UNLESS(memory.Read32Acquire(p.buffer + ReadOffset, read) &&
                 memory.Read32Acquire(p.buffer + WriteOffset, write) && read < slots &&
                 write < slots,
             ResultInvalidAddressInfo);
    p.host = p.sink.AcquireSinkStream(p.system, channels, "sysmix-" + std::to_string(p.id),
                                      p.input_stream ? AudioCore::Sink::StreamType::In
                                                     : AudioCore::Sink::StreamType::Sysmix);
    if (p.input_stream && (!p.host || !p.host->IsReady())) {
        p.UseSilentInput(channels);
    }
    if (!p.host || !p.host->IsReady()) {
        p.ReleaseHost();
        R_RETURN(ResultOperationFailed);
    }
    p.slots = static_cast<u32>(slots);
    p.format = format;
    p.frame_bytes = frame_bytes;
    p.consumer = p.input_stream ? write : read;
    p.channels = channels;
    p.faulted = false;
    p.open = true;
    p.engaged = false;
    p.gain = 1.0f;
    p.counters = {};
    p.state_event->Signal(p.system.Kernel());
    p.Notify(static_cast<u32>((write + slots - read) % slots));
    LOG_INFO(Service_Audio,
             "sysmix stream {} host ready: input={} sample type {} channels={} 48000 slots={} "
             "payload={:#x}",
             p.id, p.input_stream, sample_type, channels, p.slots, PayloadOffset);
    R_SUCCEED();
}

void SysmixOutput::Close() {
    impl->Close();
}

Result SysmixOutput::SetEngaged(bool engaged) {
    auto& p = *impl;
    std::scoped_lock lock{p.mutex};
    R_UNLESS(p.open && !p.faulted && p.host && p.host->IsReady(), ResultOperationFailed);
    if (p.engaged == engaged) {
        R_SUCCEED();
    }
    if (engaged) {
        p.host->Start();
        if (p.input_stream && (!p.host->IsReady() || p.host->IsPaused())) {
            p.UseSilentInput(p.channels);
            p.host->Start();
        }
        R_UNLESS(p.host->IsReady() && !p.host->IsPaused(), ResultOperationFailed);
    } else {
        p.host->Stop();
        R_UNLESS(p.host->IsReady(), p.Fault(ResultOperationFailed));
    }
    p.engaged = engaged;
    p.state_event->Signal(p.system.Kernel());
    R_SUCCEED();
}

Result SysmixOutput::SetDataNotification(u32 mode, s32 threshold) {
    auto& p = *impl;
    std::scoped_lock lock{p.mutex};
    if (mode != 0 && mode != 2) {
        if (SysmixAudioStatsEnabled()) {
            ++p.stats.notif_fails;
        }
        R_THROW(ResultNotSupported);
    }
    if (!p.open || p.faulted || threshold < 0 || static_cast<u32>(threshold) >= p.slots) {
        if (SysmixAudioStatsEnabled()) {
            ++p.stats.notif_fails;
        }
        R_THROW(ResultInvalidArgument);
    }
    u32 read{}, write{}, filled{};
    R_UNLESS(p.ReadOccupancy(read, write, filled), p.Fault());
    p.data_mode = mode;
    p.threshold = threshold;
    p.Notify(filled);
    R_SUCCEED();
}

/**
 * Discard up to frames of buffered data (zero: all of it) by moving the read cursor.
 * Input: captured frames the game has not read; zero also drains pending host capture.
 * Output: frames the game queued that the host has not played yet. Xenoblade Chronicles DE
 * (Switch 2 Edition) purges its output stream when it opens the controller applet after a
 * docked/handheld switch, and aborts (2153-0002) if this fails.
 * Cursor contention is retried, then returns OperationFailed with purged zero while the stream
 * stays engaged. Invalid memory or cursor ownership still faults the stream.
 */
Result SysmixOutput::Purge(u32 frames, u32& purged) {
    auto& p = *impl;
    std::scoped_lock lock{p.mutex};
    purged = 0;
    R_UNLESS(p.open && !p.faulted, ResultOperationFailed);
    auto& memory = p.process->GetMemory();
    u32 read{}, write{}, filled{};
    // Input: the guest owns the read cursor and may advance it while this call is in flight.
    // Output: Pump moves it, under the same mutex.
    for (u32 attempt = 0; attempt < 8; ++attempt) {
        R_UNLESS(p.ReadOccupancy(read, write, filled), p.Fault());
        const auto count = frames == 0 ? filled : std::min(frames, filled);
        const u32 next = (read + count) % p.slots;
        if (!memory.WriteExclusive32(p.buffer + ReadOffset, next, read)) {
            continue;
        }
        if (!p.input_stream) {
            // The read cursor is the one this side owns for output (as in Pump).
            p.consumer = next;
        }
        R_UNLESS(p.ReadOccupancy(read, write, filled), p.Fault());
        purged = count;
        if (SysmixAudioStatsEnabled()) {
            ++p.stats.purges;
            p.stats.purge_frames += count;
        }
        if (frames == 0 && p.input_stream) {
            p.host->DrainInputSamples(0x10000);
        }
        p.Notify(filled);
        R_SUCCEED();
    }
    R_UNLESS(p.ReadOccupancy(read, write, filled), p.Fault());
    if (SysmixAudioStatsEnabled()) {
        ++p.stats.purge_fails;
    }
    R_RETURN(ResultOperationFailed);
}

Result SysmixOutput::SetGain(f32 gain, s64 ramp_ns) {
    if (ramp_ns != 0) {
        if (SysmixAudioStatsEnabled()) {
            std::scoped_lock lock{impl->mutex};
            ++impl->stats.gain_fails;
        }
        R_THROW(ResultNotSupported);
    }
    if (!std::isfinite(gain) || gain < 0.0f || gain > 128.0f) {
        if (SysmixAudioStatsEnabled()) {
            std::scoped_lock lock{impl->mutex};
            ++impl->stats.gain_fails;
        }
        R_THROW(ResultInvalidArgument);
    }
    std::scoped_lock lock{impl->mutex};
    impl->gain = gain;
    R_SUCCEED();
}

f32 SysmixOutput::GetGain() const {
    std::scoped_lock lock{impl->mutex};
    return impl->gain;
}

u32 SysmixOutput::GetState() const {
    std::scoped_lock lock{impl->mutex};
    return impl->open && !impl->faulted ? (impl->engaged ? 2 : 1) : 0;
}

/// Transfer bounded PCM between host audio and the guest ring, preserving cursor ownership.
void SysmixOutput::Pump() {
    auto& p = *impl;
    std::unique_lock lock{p.mutex, std::try_to_lock};
    if (!lock || !p.open || p.faulted || p.system.IsShuttingDown()) {
        return;
    }
    ++p.counters.ticks;
    u32 read{}, write{}, filled{};
    if (!p.ReadOccupancy(read, write, filled)) {
        p.Fault();
        return;
    }
    if (!p.engaged) {
        p.Notify(filled);
        return;
    }
    if (!p.host->IsReady()) {
        p.Fault(ResultOperationFailed);
        return;
    }
    if (p.input_stream) {
        const auto available = std::min(p.slots - 1 - filled, BlockFrames);
        if (!available) {
            ++p.counters.backpressure;
            p.Notify(filled);
            return;
        }
        const auto captured = p.host->DrainInputSamples(available);
        const auto taken = static_cast<u32>(captured.size() / p.channels);
        if (!taken) {
            p.Notify(filled);
            return;
        }
        u32 nonzero{};
        for (u32 frame = 0; frame < taken; ++frame) {
            bool audible{};
            for (u32 channel = 0; channel < p.channels; ++channel) {
                const auto index = frame * p.channels + channel;
                const auto value =
                    std::clamp(static_cast<f32>(captured[index]) * p.gain, -32768.0f, 32767.0f);
                audible |= value != 0;
                if (p.format == AudioCore::SampleFormat::PcmInt16) {
                    const auto sample = static_cast<s16>(value);
                    std::memcpy(p.input.data() + index * sizeof(sample), &sample, sizeof(sample));
                } else {
                    const auto sample = value / 32768.0f;
                    std::memcpy(p.input.data() + index * sizeof(sample), &sample, sizeof(sample));
                }
            }
            nonzero += audible;
        }
        const auto first = std::min(taken, p.slots - write);
        const auto second = taken - first;
        auto& memory = p.process->GetMemory();
        if (!memory.WriteBlock(p.buffer + PayloadOffset + u64{write} * p.frame_bytes,
                               p.input.data(), first * p.frame_bytes) ||
            (second &&
             !memory.WriteBlock(p.buffer + PayloadOffset, p.input.data() + first * p.frame_bytes,
                                second * p.frame_bytes)) ||
            !memory.WriteExclusive32(p.buffer + WriteOffset, (write + taken) % p.slots, write)) {
            p.Fault();
            return;
        }
        p.consumer = (write + taken) % p.slots;
        p.counters.copied_frames += taken;
        p.counters.accepted_frames += taken;
        p.counters.nonzero_frames += nonzero;
        ++p.counters.admitted_blocks;
        if (!p.ReadOccupancy(read, write, filled)) {
            p.Fault();
            return;
        }
        p.Notify(filled);
        if (p.counters.admitted_blocks <= 3 || p.counters.ticks % 400 == 0) {
            LOG_INFO(Service_Audio, "sysmix input {}: captured={} nonzero={} filled={}", p.id,
                     p.counters.accepted_frames, p.counters.nonzero_frames, filled);
        }
        return;
    }
    // Host callbacks need several guest blocks at once (for example 1024 versus 240 frames).
    // One block per tick leaves the host at a fragile clock phase: even submillisecond jitter
    // can insert silence while PCM is still waiting in the guest ring. Refill the bounded host
    // queue from available whole blocks. Snapshot the budget so a concurrent consumer cannot
    // keep this timing callback running indefinitely; input capture keeps its one-block cadence.
    const u32 queue_limit = p.host->SysmixQueueLimit();
    const u32 queued = p.host->GetQueueSize();
    p.NoteFilled(filled);
    if (queued >= queue_limit) {
        ++p.counters.backpressure;
        if (p.counters.ticks % 400 == 0) {
            p.LogStatus(filled);
        }
        p.MaybeLogWindowStats();
        return;
    }
    bool log_status = p.counters.admitted_blocks < 3 || p.counters.ticks % 400 == 0;
    const bool debug_audio = Common::Log::IsLevelEnabled(Common::Log::Class::Service_Audio,
                                                         Common::Log::Level::Debug);
    for (u32 block_index = queued; block_index < queue_limit; ++block_index) {
        const u32 taken = std::min(filled, BlockFrames);
        // A short block is padded with silence. That is right for a real underrun, but while the
        // host still has audio to play the guest is only a little behind this tick, and padding
        // would cut a gap into continuous audio. Wait for a whole block until the host drains, so a
        // guest that waits on fewer than BlockFrames frames (a high notification threshold) still
        // makes progress. The queue size alone is not enough: it is zero while the last block is
        // still playing.
        if (taken < BlockFrames && p.host->HasPendingAudio()) {
            ++p.counters.deferred;
            p.Notify(filled);
            return;
        }
        const u32 first = std::min(taken, p.slots - read);
        const u32 second = taken - first;
        auto& memory = p.process->GetMemory();
        if ((first && !memory.ReadBlock(p.buffer + PayloadOffset + u64{read} * p.frame_bytes,
                                        p.input.data(), first * p.frame_bytes)) ||
            (second &&
             !memory.ReadBlock(p.buffer + PayloadOffset, p.input.data() + first * p.frame_bytes,
                               second * p.frame_bytes))) {
            p.Fault();
            return;
        }
        p.counters.copied_frames += taken;
        const u32 channels = p.channels;
        const u32 total_samples = taken * channels;
        const u32 block_samples = BlockFrames * channels;
        const f32 gain = p.gain;
        const u8* const src = p.input.data();
        s16* const dst = p.output.data();
        if (p.format == AudioCore::SampleFormat::PcmInt16) {
            if (gain == 1.0f) {
                if (total_samples != 0) {
                    std::memcpy(dst, src, total_samples * sizeof(s16));
                }
            } else {
                for (u32 i = 0; i < total_samples; ++i) {
                    s16 sample;
                    std::memcpy(&sample, src + i * sizeof(s16), sizeof(s16));
                    const f32 scaled = static_cast<f32>(sample) * gain;
                    f32 clamped = scaled > -32768.0f ? scaled : -32768.0f;
                    clamped = clamped < 32767.0f ? clamped : 32767.0f;
                    dst[i] = static_cast<s16>(static_cast<s32>(clamped));
                }
            }
        } else {
            const f32 scale = gain * 32768.0f;
#if defined(ARCHITECTURE_x86_64)
            if (Common::g_cpu_caps.avx2) [[likely]] {
                ConvertF32ToS16Avx2(src, dst, total_samples, scale);
            } else
#endif
            {
                ConvertF32ToS16Scalar(src, dst, total_samples, scale);
            }
        }
        if (total_samples < block_samples) [[unlikely]] {
            std::memset(dst + total_samples, 0, (block_samples - total_samples) * sizeof(s16));
        }
        u32 nonzero{};
        // Skip the per-frame diagnostic nonzero scan in steady-state gameplay once initial blocks
        // and first audible audio have been observed, unless LogStatus or Debug audio logging runs.
        const bool track_nonzero = p.counters.admitted_blocks < 16 ||
                                   p.counters.nonzero_frames == 0 || log_status || debug_audio;
        if (track_nonzero) {
            if (channels == 2) {
                for (u32 frame = 0; frame < taken; ++frame) {
                    u32 frame_word{};
                    std::memcpy(&frame_word, dst + frame * 2, sizeof(u32));
                    nonzero += (frame_word != 0) ? 1U : 0U;
                }
            } else if (channels == 6) {
                for (u32 frame = 0; frame < taken; ++frame) {
                    const s16* const f = dst + frame * 6;
                    nonzero += ((f[0] | f[1] | f[2] | f[3] | f[4] | f[5]) != 0) ? 1U : 0U;
                }
            } else {
                for (u32 frame = 0; frame < taken; ++frame) {
                    s16 acc = 0;
                    for (u32 channel = 0; channel < channels; ++channel) {
                        acc |= dst[frame * channels + channel];
                    }
                    nonzero += (acc != 0) ? 1U : 0U;
                }
            }
        }
        AudioCore::Sink::SinkBuffer block{BlockFrames, 0, p.counters.admitted_blocks, false};
        if (!p.host->TryAppendOutputBlock(block,
                                          std::span{p.output}.first(BlockFrames * p.channels))) {
            if (!p.host->IsReady()) {
                p.Fault(ResultOperationFailed);
                return;
            }
            ++p.counters.backpressure;
            p.counters.retried_frames += taken;
            if (p.counters.backpressure <= 3) {
                LOG_INFO(Service_Audio, "sysmix stream {} host full: accepted={} blocks={}", p.id,
                         p.counters.accepted_frames, p.counters.admitted_blocks);
            }
            if (p.counters.ticks % 400 == 0) {
                p.LogStatus(filled);
            }
            return;
        }
        ++p.counters.admitted_blocks;
        if (taken < BlockFrames) {
            p.counters.padded_frames += BlockFrames - taken;
        }
        const u32 next = (read + taken) % p.slots;
        if (!memory.WriteExclusive32(p.buffer + ReadOffset, next, read)) {
            p.Fault();
            return;
        }
        const u32 prev_consumer = p.consumer;
        p.consumer = next;
        // ReadOccupancy validates that the exclusive store actually published to mapped memory
        // (WriteExclusive32 returns true on unmapped pages) and refreshes write/filled in one pass.
        if (!p.ReadOccupancy(read, write, filled)) {
            p.consumer = prev_consumer;
            p.Fault();
            return;
        }
        p.counters.accepted_frames += taken;
        p.counters.nonzero_frames += nonzero;
        p.Notify(filled);
        log_status |= nonzero && p.counters.nonzero_frames == nonzero;
        // Never pad another block merely to fill host headroom. Leave a short guest tail for the
        // next tick; the existing empty-host path above can still pad a genuine underrun.
        if (filled < BlockFrames) {
            break;
        }
    }
    if (log_status) {
        p.LogStatus(filled);
    }
    p.MaybeLogWindowStats();
}

void SysmixOutput::NoteUnsupportedCommand(u32 command_id) {
    if (!SysmixAudioStatsEnabled()) {
        return;
    }
    std::scoped_lock lock{impl->mutex};
    ++impl->stats.unsupported_cmds;
    if (impl->stats.unsupported_cmds <= 4) {
        LOG_WARNING(Service_Audio, "Nx2AudioStats sysmix stream={} unsupported cmd {}", impl->id,
                    command_id);
    }
}

Kernel::KReadableEvent* SysmixOutput::GetStateEvent() {
    return impl->state_event ? &impl->state_event->GetReadableEvent() : nullptr;
}

Kernel::KReadableEvent* SysmixOutput::GetDataEvent() {
    return impl->data_event ? &impl->data_event->GetReadableEvent() : nullptr;
}

SysmixOutputCounters SysmixOutput::GetCounters() const {
    std::scoped_lock lock{impl->mutex};
    return impl->counters;
}

bool SysmixOutput::IsOwnedBy(const Kernel::KProcess* process) const {
    return impl->process.GetPointerUnsafe() == process;
}

} // namespace Service::Audio
