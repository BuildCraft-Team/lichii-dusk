// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <cstddef>
#include <memory>

#include <catch2/catch_test_macros.hpp>

#include "shader_recompiler/shader_info.h"
#include "video_core/renderer_vulkan/pipeline_stores.h"
#include "video_core/renderer_vulkan/render_pass_stores.h"

namespace {

using namespace Vulkan;

constexpr std::size_t Vertex = 0;
constexpr std::size_t Geometry = 3;
constexpr std::size_t Fragment = 4;
using Stages = std::array<Shader::Info, 5>;

constexpr VkAccessFlags BufferReads = VK_ACCESS_UNIFORM_READ_BIT |
                                      VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT |
                                      VK_ACCESS_INDEX_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;

template <typename Descriptor>
Descriptor Written(bool is_written) {
    Descriptor desc{};
    desc.count = 1;
    desc.is_written = is_written;
    return desc;
}

/// The stores of a pipeline whose shader at `stage` is what `change` makes of an empty one.
template <typename Change>
ShaderStores With(std::size_t stage, Change&& change) {
    const auto infos = std::make_unique<Stages>();
    change((*infos)[stage]);
    return StoresOf(*infos);
}

void WriteImage(Shader::Info& info) {
    info.image_descriptors.push_back(Written<Shader::ImageDescriptor>(true));
}

} // Anonymous namespace

TEST_CASE("Shaders that only read have no stores", "[video_core][render_pass_stores]") {
    REQUIRE_FALSE(With(Fragment, [](Shader::Info&) {}));
    REQUIRE_FALSE(With(Fragment, [](Shader::Info& info) {
        info.storage_buffers_descriptors.push_back(
            Written<Shader::StorageBufferDescriptor>(false));
        info.image_descriptors.push_back(Written<Shader::ImageDescriptor>(false));
        info.image_buffer_descriptors.push_back(Written<Shader::ImageBufferDescriptor>(false));
    }));
}

TEST_CASE("Every way to write a buffer counts as one", "[video_core][render_pass_stores]") {
    const auto check = [](auto&& change) {
        for (const std::size_t stage : {Vertex, Geometry, Fragment}) {
            const ShaderStores stores = With(stage, change);
            REQUIRE(stores);
            REQUIRE(stores.buffers);
        }
    };
    check([](Shader::Info& info) { info.stores_global_memory = true; });
    check([](Shader::Info& info) { info.has_unrouted_global_write = true; });
    check([](Shader::Info& info) {
        info.storage_buffers_descriptors.push_back(Written<Shader::StorageBufferDescriptor>(true));
    });
    // A storage texel buffer: an image for the shader, buffer memory for whoever reads it next.
    check([](Shader::Info& info) {
        info.image_buffer_descriptors.push_back(Written<Shader::ImageBufferDescriptor>(true));
    });
    check([](Shader::Info& info) {
        WriteImage(info);
        info.image_buffer_descriptors.push_back(Written<Shader::ImageBufferDescriptor>(true));
    });
    // An atomic whose target no descriptor shows.
    check([](Shader::Info& info) { info.uses_atomic_image_u32 = true; });
}

TEST_CASE("Only fragment shaders narrow the stage", "[video_core][render_pass_stores]") {
    const ShaderStores fragment = With(Fragment, WriteImage);
    REQUIRE(fragment.stages == VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    REQUIRE_FALSE(fragment.buffers);
    REQUIRE((With(Vertex, WriteImage).stages & VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT) != 0);
    REQUIRE((With(Geometry, WriteImage).stages & VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT) != 0);
}

TEST_CASE("A pass keeps the widest stores of its draws", "[video_core][render_pass_stores]") {
    ShaderStores pass{};
    REQUIRE_FALSE(pass);
    pass |= With(Fragment, WriteImage);
    REQUIRE_FALSE(pass.buffers);
    pass |= With(Vertex, [](Shader::Info& info) { info.stores_global_memory = true; });
    pass |= With(Fragment, WriteImage);
    REQUIRE(pass.buffers);
    REQUIRE((pass.stages & VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT) != 0);
    REQUIRE((pass.stages & VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT) != 0);
}

TEST_CASE("The barrier after a pass covers what it wrote", "[video_core][render_pass_stores]") {
    constexpr VkAccessFlags Shaders = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    constexpr VkAccessFlags Transfers = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;

    // Attachments alone: as in v4.5.
    const PassEndBarrier plain = MakePassEndBarrier(3, {});
    REQUIRE(plain.src_stages == (VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                 VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                 VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT));
    REQUIRE(plain.src_access == (VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT));
    REQUIRE(plain.dst_stages == vk::PIPELINE_STAGE_GRAPHICS_COMPUTE);
    REQUIRE((plain.dst_access & (Transfers | BufferReads)) == 0);
    REQUIRE((plain.dst_access & Shaders) == Shaders);

    // Storage images, also with no attachments: shaders and copies.
    for (const u8 aspects : {u8{0}, u8{1}, u8{2}, u8{3}}) {
        const PassEndBarrier images =
            MakePassEndBarrier(aspects, {VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, false});
        REQUIRE((images.src_stages & VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT) != 0);
        REQUIRE((images.src_access & VK_ACCESS_SHADER_WRITE_BIT) != 0);
        REQUIRE(images.dst_stages == vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER);
        REQUIRE((images.dst_access & (Shaders | Transfers)) == (Shaders | Transfers));
        REQUIRE((images.dst_access & BufferReads) == 0);
    }

    // Buffers: every way to read one.
    const PassEndBarrier any = MakePassEndBarrier(1, ShaderStores::Any());
    REQUIRE((any.src_stages & VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT) != 0);
    REQUIRE((any.dst_access & (Shaders | Transfers | BufferReads)) ==
            (Shaders | Transfers | BufferReads));
}
