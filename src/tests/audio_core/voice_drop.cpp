// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "audio_core/renderer/command/command_buffer.h"
#include "audio_core/renderer/command/command_list_header.h"
#include "audio_core/renderer/command/icommand.h"
#include "audio_core/renderer/system.h"
#include "audio_core/renderer/voice/voice_channel_resource.h"
#include "audio_core/renderer/voice/voice_context.h"
#include "audio_core/renderer/voice/voice_info.h"
#include "audio_core/renderer/voice/voice_state.h"

namespace {

using namespace AudioCore::Renderer;

struct StubCommand final : ICommand {
    void Dump(const AudioCore::ADSP::AudioRenderer::CommandListProcessor&, std::string&) override {}
    void Process(const AudioCore::ADSP::AudioRenderer::CommandListProcessor&) override {}
    bool Verify(const AudioCore::ADSP::AudioRenderer::CommandListProcessor&) override {
        return true;
    }
};

constexpr u32 MakeVoiceNodeId(u32 voice_index) {
    return (1U << 28) | ((voice_index & 0xFFFU) << 16);
}

struct VoiceDropFixture {
    static constexpr u32 VoiceCount = 4;
    std::array<VoiceInfo*, VoiceCount> sorted_infos{};
    std::array<VoiceInfo, VoiceCount> infos{};
    std::array<VoiceChannelResource, VoiceCount> resources{
        VoiceChannelResource{0}, VoiceChannelResource{1}, VoiceChannelResource{2},
        VoiceChannelResource{3}};
    std::array<VoiceState, VoiceCount> cpu_states{};
    std::array<VoiceState, VoiceCount> dsp_states{};
    VoiceContext voice_context{};
    std::vector<u8> raw_buffer{};
    CommandBuffer command_buffer{};
    std::vector<StubCommand*> commands{};

    VoiceDropFixture() {
        voice_context.Initialize(sorted_infos, infos, resources, cpu_states, dsp_states, VoiceCount);
        for (u32 i = 0; i < VoiceCount; ++i) {
            infos[i].priority = AudioCore::LowestVoicePriority;
            infos[i].voice_dropped = false;
        }
        raw_buffer.resize(sizeof(CommandListHeader) + 32 * sizeof(StubCommand));
        command_buffer.command_list = raw_buffer;
        command_buffer.size = sizeof(CommandListHeader);
        command_buffer.count = 0;
    }

    StubCommand* Append(CommandId type, u32 node_id, u32 est_time, bool enabled = true) {
        auto* cmd = std::construct_at(
            reinterpret_cast<StubCommand*>(raw_buffer.data() + command_buffer.size));
        cmd->magic = CommandMagic;
        cmd->enabled = enabled;
        cmd->type = type;
        cmd->size = static_cast<s16>(sizeof(StubCommand));
        cmd->estimated_process_time = est_time;
        cmd->node_id = node_id;
        command_buffer.size += sizeof(StubCommand);
        command_buffer.count++;
        commands.push_back(cmd);
        return cmd;
    }
};

} // namespace

TEST_CASE("DropVoiceCommands saturates estimated time instead of underflowing u32",
          "[audio_core][renderer]") {
    VoiceDropFixture f;
    // Voice 0's single command has an estimate larger than estimated_process_time; unsigned
    // subtraction would wrap to ~4 billion and force voice 1 to be dropped as well.
    auto* v0_src = f.Append(CommandId::DataSourcePcmInt16Version2, MakeVoiceNodeId(0), 2000);
    auto* v1_src = f.Append(CommandId::DataSourcePcmInt16Version2, MakeVoiceNodeId(1), 500);

    const u32 dropped =
        System::DropVoiceCommands(f.command_buffer, f.voice_context, 1500, 1000, 1.0f);

    CHECK(dropped == 1);
    CHECK(f.infos[0].voice_dropped);
    CHECK_FALSE(v0_src->enabled);
    CHECK_FALSE(f.infos[1].voice_dropped);
    CHECK(v1_src->enabled);
}

TEST_CASE("DropVoiceCommands drops consecutive voices without losing command index alignment",
          "[audio_core][renderer]") {
    VoiceDropFixture f;
    // Three voices (total 3300), time_limit = 500: all 3 voices must be dropped. With the old
    // extra `i++` at the end of the outer loop, dropping voices 0 and 1 desynchronized `i` from
    // `command_list` so voice 2 was skipped.
    auto* v0_src = f.Append(CommandId::DataSourcePcmInt16Version2, MakeVoiceNodeId(0), 600);
    auto* v0_vol = f.Append(CommandId::VolumeRamp, MakeVoiceNodeId(0), 500);
    auto* v1_depop = f.Append(CommandId::DepopPrepare, MakeVoiceNodeId(1), 100, false);
    auto* v1_src = f.Append(CommandId::DataSourcePcmInt16Version2, MakeVoiceNodeId(1), 600);
    auto* v1_vol = f.Append(CommandId::VolumeRamp, MakeVoiceNodeId(1), 500);
    auto* v2_src = f.Append(CommandId::DataSourcePcmInt16Version2, MakeVoiceNodeId(2), 600);
    auto* v2_vol = f.Append(CommandId::VolumeRamp, MakeVoiceNodeId(2), 500);

    // Need to drop 3 voices if limit is 500: with the old extra `i++` bug, dropping voices 0 and 1
    // advanced `i` past `count` prematurely so voice 2 was never reached.
    const u32 dropped =
        System::DropVoiceCommands(f.command_buffer, f.voice_context, 3300, 500, 1.0f);

    CHECK(dropped == 3);
    CHECK(f.infos[0].voice_dropped);
    CHECK(f.infos[1].voice_dropped);
    CHECK(f.infos[2].voice_dropped);
    CHECK_FALSE(v0_src->enabled);
    CHECK_FALSE(v0_vol->enabled);
    CHECK(v1_depop->enabled);
    CHECK_FALSE(v1_src->enabled);
    CHECK_FALSE(v1_vol->enabled);
    CHECK_FALSE(v2_src->enabled);
    CHECK_FALSE(v2_vol->enabled);
}

TEST_CASE("DropVoiceCommands stops before HighestVoicePriority", "[audio_core][renderer]") {
    VoiceDropFixture f;
    f.infos[1].priority = AudioCore::HighestVoicePriority;

    auto* v0_src = f.Append(CommandId::DataSourcePcmInt16Version2, MakeVoiceNodeId(0), 500);
    auto* v1_src = f.Append(CommandId::DataSourcePcmInt16Version2, MakeVoiceNodeId(1), 500);

    const u32 dropped =
        System::DropVoiceCommands(f.command_buffer, f.voice_context, 2000, 100, 1.0f);

    CHECK(dropped == 1);
    CHECK(f.infos[0].voice_dropped);
    CHECK_FALSE(v0_src->enabled);
    CHECK_FALSE(f.infos[1].voice_dropped);
    CHECK(v1_src->enabled);
}
