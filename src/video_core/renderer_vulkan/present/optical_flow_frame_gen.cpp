// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <vector>

#include "video_core/renderer_vulkan/present/optical_flow_frame_gen.h"
#include "video_core/renderer_vulkan/present/util.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/vulkan_common/vulkan_device.h"

#include "video_core/host_shaders/frame_gen_game_motion_comp_spv.h"
#include "video_core/host_shaders/frame_gen_interpolation_comp_spv.h"
#include "video_core/host_shaders/frame_gen_flow_search_comp_spv.h"
#include "video_core/host_shaders/frame_gen_luma_downsample_comp_spv.h"
#include "video_core/host_shaders/frame_gen_splat_comp_spv.h"
#include "video_core/host_shaders/frame_gen_static_comp_spv.h"

namespace Vulkan {

namespace {

// ── Precise pipeline barriers ──────────────────────────────────────────

VkImageMemoryBarrier MakeBarrier(VkImage image, VkAccessFlags src_access,
                                 VkAccessFlags dst_access, VkImageLayout old_layout,
                                 VkImageLayout new_layout) {
    return VkImageMemoryBarrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = src_access,
        .dstAccessMask = dst_access,
        .oldLayout = old_layout,
        .newLayout = new_layout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
}

void DiscardForComputeWrite(vk::CommandBuffer cmdbuf, VkImage image) {
    const auto barrier = MakeBarrier(image, 0, VK_ACCESS_SHADER_WRITE_BIT,
                                     VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, {}, {}, barrier);
}

// ── Batched dual-copy ──────────────────────────────────────────────────
// Copy one source image into TWO destinations with only 3 barrier calls
// instead of 6 (avoiding redundant source transitions).
void CopyImageToTwo(vk::CommandBuffer cmdbuf, VkImage source,
                    VkImage dest_a, VkImage dest_b, VkExtent2D extent) {
    const VkImageCopy region{
        .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .srcOffset = {0, 0, 0},
        .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .dstOffset = {0, 0, 0},
        .extent = {extent.width, extent.height, 1},
    };

    // 1. Transition source → TRANSFER_SRC, both dests → TRANSFER_DST (batched)
    const std::array before{
        MakeBarrier(source, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
        MakeBarrier(dest_a, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
        MakeBarrier(dest_b, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
    };
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                               VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                               VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, {}, {}, before);

    // 2. Copy source → dest_a, then source → dest_b (source stays TRANSFER_SRC)
    cmdbuf.CopyImage(source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dest_a,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region);
    cmdbuf.CopyImage(source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dest_b,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region);

    // 3. Transition all three back to GENERAL (batched)
    const std::array after{
        MakeBarrier(source, VK_ACCESS_TRANSFER_READ_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL),
        MakeBarrier(dest_a, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL),
        MakeBarrier(dest_b, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL),
    };
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                               VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                           0, {}, {}, after);
}

void CopyImageToImage(vk::CommandBuffer cmdbuf, VkImage source, VkImage destination,
                      VkExtent2D extent) {
    const VkImageCopy region{
        .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .srcOffset = {0, 0, 0},
        .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .dstOffset = {0, 0, 0},
        .extent = {extent.width, extent.height, 1},
    };

    const std::array before{
        MakeBarrier(source, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
        MakeBarrier(destination, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
    };
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                               VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                               VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, {}, {}, before);

    cmdbuf.CopyImage(source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, destination,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region);

    const std::array after{
        MakeBarrier(source, VK_ACCESS_TRANSFER_READ_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL),
        MakeBarrier(destination, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL),
    };
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                               VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                           0, {}, {}, after);
}

} // anonymous namespace

struct DownsamplePushConstants {
    s32 destination_width;
    s32 destination_height;
    s32 is_color;
};

struct SearchPushConstants {
    s32 width;
    s32 height;
    s32 radius;
    s32 has_coarse;
    s32 subpixel;
};

struct InterpPushConstants {
    float inv_render_w;
    float inv_render_h;
    float render_w;
    float render_h;
    float motion_w;
    float motion_h;
    float blend_factor;
    s32 game_motion;
};

struct GameMotionPushConstants {
    float screen_x;
    float screen_y;
    float screen_w;
    float screen_h;
    float crop_x;
    float crop_y;
    float crop_w;
    float crop_h;
    float motion_scale_x;
    float motion_scale_y;
    s32 width;
    s32 height;
    s32 render_width;
    s32 render_height;
    s32 depth_inverted;
};

struct SplatPushConstants {
    s32 width;
    s32 height;
    float to_current;
    s32 pass_index;
};

struct StaticPushConstants {
    s32 width;
    s32 height;
    s32 reset;
    s32 tonemap;
};

namespace {

/// Full search radius at the coarsest level, in its pixels (32 frame pixels each).
constexpr s32 COARSE_SEARCH_RADIUS = 6;

constexpr VkDescriptorType SAMPLED = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
constexpr VkDescriptorType STORAGE = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;

vk::DescriptorSetLayout CreateSetLayout(const Device& device,
                                        std::span<const VkDescriptorType> types) {
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    for (u32 binding = 0; binding < types.size(); ++binding) {
        bindings.push_back(VkDescriptorSetLayoutBinding{
            .binding = binding,
            .descriptorType = types[binding],
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            .pImmutableSamplers = nullptr,
        });
    }
    return device.GetLogical().CreateDescriptorSetLayout(VkDescriptorSetLayoutCreateInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .bindingCount = static_cast<u32>(bindings.size()),
        .pBindings = bindings.data(),
    });
}

/// `samplers` sampled images, then one storage image.
vk::DescriptorSetLayout CreateComputeSetLayout(const Device& device, u32 samplers) {
    std::vector<VkDescriptorType> types(samplers, SAMPLED);
    types.push_back(STORAGE);
    return CreateSetLayout(device, types);
}

vk::PipelineLayout CreateComputePipelineLayout(const Device& device,
                                               const vk::DescriptorSetLayout& set_layout,
                                               u32 push_size) {
    const VkPushConstantRange range{
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = push_size,
    };
    return device.GetLogical().CreatePipelineLayout(VkPipelineLayoutCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .setLayoutCount = 1,
        .pSetLayouts = set_layout.address(),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &range,
    });
}

vk::Pipeline CreateComputePipeline(const Device& device, const vk::PipelineLayout& layout,
                                   const vk::ShaderModule& shader) {
    return device.GetLogical().CreateComputePipeline(VkComputePipelineCreateInfo{
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .stage{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = *shader,
            .pName = "main",
            .pSpecializationInfo = nullptr,
        },
        .layout = *layout,
        .basePipelineHandle = VK_NULL_HANDLE,
        .basePipelineIndex = 0,
    });
}

void ComputeToComputeBarrier(vk::CommandBuffer cmdbuf) {
    static constexpr VkMemoryBarrier barrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, barrier);
}

u32 GroupCount(u32 size) {
    return (size + 15) / 16;
}

/// Descriptor writes for a set written each use; holds the image infos they point to.
class SetWriter {
public:
    explicit SetWriter(VkDescriptorSet set_) : set{set_} {
        infos.reserve(16);
    }

    void Sampled(VkSampler sampler, VkImageView view) {
        writes.push_back(CreateWriteDescriptorSet(infos, sampler, view, set, binding++));
    }

    void Storage(VkImageView view) {
        infos.push_back(VkDescriptorImageInfo{
            .sampler = VK_NULL_HANDLE,
            .imageView = view,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
        });
        writes.push_back(VkWriteDescriptorSet{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .pNext = nullptr,
            .dstSet = set,
            .dstBinding = binding++,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = STORAGE,
            .pImageInfo = &infos.back(),
            .pBufferInfo = nullptr,
            .pTexelBufferView = nullptr,
        });
    }

    VkDescriptorSet Write(const Device& device) {
        device.GetLogical().UpdateDescriptorSets(writes, {});
        return set;
    }

private:
    VkDescriptorSet set;
    u32 binding{};
    std::vector<VkDescriptorImageInfo> infos;
    std::vector<VkWriteDescriptorSet> writes;
};

constexpr std::array INTERP_BINDINGS{SAMPLED, SAMPLED, SAMPLED, STORAGE, STORAGE,
                                     SAMPLED, SAMPLED, SAMPLED, SAMPLED};
constexpr std::array GAME_MOTION_BINDINGS{SAMPLED, SAMPLED, STORAGE, STORAGE};
constexpr std::array SPLAT_BINDINGS{SAMPLED, SAMPLED, STORAGE, STORAGE};
constexpr std::array STATIC_BINDINGS{SAMPLED, STORAGE, STORAGE};

} // Anonymous namespace

bool OpticalFlowFrameGen::IsSupported(const Device& device) {
    if (!device.IsStorageImageExtendedFormatsSupported()) {
        return false;
    }
    const auto physical = device.GetPhysical();
    const auto has_optimal = [&](VkFormat format, VkFormatFeatureFlags required) {
        const VkFormatFeatureFlags supported =
            physical.GetFormatProperties(format).optimalTilingFeatures;
        return (supported & required) == required;
    };
    constexpr VkFormatFeatureFlags storage_and_sampled =
        VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    constexpr VkFormatFeatureFlags storage_and_linear =
        storage_and_sampled | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    return has_optimal(VK_FORMAT_R32_UINT, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT |
                                               VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT |
                                               VK_FORMAT_FEATURE_TRANSFER_DST_BIT) &&
           has_optimal(VK_FORMAT_R16_SFLOAT, storage_and_linear) &&
           has_optimal(VK_FORMAT_R16G16_SFLOAT, storage_and_linear) &&
           has_optimal(VK_FORMAT_R32_SFLOAT, storage_and_sampled) &&
           has_optimal(VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) &&
           has_optimal(VK_FORMAT_R8_UNORM, storage_and_sampled);
}

OpticalFlowFrameGen::OpticalFlowFrameGen(const Device& device, MemoryAllocator& memory_allocator,
                                         VkExtent2D extent, VkFormat format)
    : m_allocator{memory_allocator}, m_extent{extent}, m_format{format} {
    CreateResources(device);
    CreateShaders(device);
    CreatePipelines(device);
    WriteFlowDescriptors(device);
    m_initialized = true;
}

OpticalFlowFrameGen::~OpticalFlowFrameGen() = default;

void OpticalFlowFrameGen::CreateResources(const Device& device) {
    // Clamped to the edge: a border colour pulled motion and colour at the frame's edges to black.
    m_linear_sampler = CreateBilinearSampler(device, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
    m_nearest_sampler = CreateNearestNeighborSampler(device);

    constexpr VkImageUsageFlags compute_sampled_usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    constexpr VkImageUsageFlags splat_key_usage =
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_STORAGE_BIT;

    m_history_image = CreateWrappedImage(
        m_allocator, m_extent, m_format,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    m_history_view = CreateWrappedImageView(device, m_history_image, m_format);

    // Current-frame copy for interpolation shader
    m_current_image = CreateWrappedImage(
        m_allocator, m_extent, m_format,
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
            VK_IMAGE_USAGE_SAMPLED_BIT);
    m_current_view = CreateWrappedImageView(device, m_current_image, m_format);

    VkExtent2D level_extent = m_extent;
    for (FlowLevel& level : m_levels) {
        level_extent = {(std::max)(1u, (level_extent.width + 1) / 2),
                        (std::max)(1u, (level_extent.height + 1) / 2)};
        level.extent = level_extent;
        for (size_t parity = 0; parity < 2; ++parity) {
            level.luma[parity] = CreateWrappedImage(m_allocator, level_extent, VK_FORMAT_R16_SFLOAT,
                                                    compute_sampled_usage);
            level.luma_view[parity] =
                CreateWrappedImageView(device, level.luma[parity], VK_FORMAT_R16_SFLOAT);
        }
        level.motion = CreateWrappedImage(m_allocator, level_extent, VK_FORMAT_R16G16_SFLOAT,
                                          compute_sampled_usage);
        level.motion_view = CreateWrappedImageView(device, level.motion, VK_FORMAT_R16G16_SFLOAT);
    }

    const VkExtent2D motion_extent = m_levels[0].extent;
    for (size_t parity = 0; parity < 2; ++parity) {
        m_depth[parity] = CreateWrappedImage(m_allocator, motion_extent, VK_FORMAT_R32_SFLOAT,
                                             compute_sampled_usage);
        m_depth_view[parity] =
            CreateWrappedImageView(device, m_depth[parity], VK_FORMAT_R32_SFLOAT);
    }
    m_splat_key =
        CreateWrappedImage(m_allocator, motion_extent, VK_FORMAT_R32_UINT, splat_key_usage);
    m_splat_key_view = CreateWrappedImageView(device, m_splat_key, VK_FORMAT_R32_UINT);
    m_splat_motion = CreateWrappedImage(m_allocator, motion_extent, VK_FORMAT_R16G16_SFLOAT,
                                        compute_sampled_usage);
    m_splat_motion_view =
        CreateWrappedImageView(device, m_splat_motion, VK_FORMAT_R16G16_SFLOAT);
    m_static_anchor = CreateWrappedImage(m_allocator, m_extent, VK_FORMAT_R8G8B8A8_UNORM,
                                         VK_IMAGE_USAGE_STORAGE_BIT);
    m_static_anchor_view =
        CreateWrappedImageView(device, m_static_anchor, VK_FORMAT_R8G8B8A8_UNORM);
    m_static_mask = CreateWrappedImage(m_allocator, m_extent, VK_FORMAT_R8_UNORM,
                                       compute_sampled_usage);
    m_static_mask_view = CreateWrappedImageView(device, m_static_mask, VK_FORMAT_R8_UNORM);

    constexpr u32 SETS = 2 * 2 * FLOW_LEVELS;
    const std::array pool_sizes{
        VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2 * 4 * FLOW_LEVELS},
        VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, SETS},
    };
    m_desc_pool = device.GetLogical().CreateDescriptorPool(VkDescriptorPoolCreateInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .maxSets = SETS,
        .poolSizeCount = static_cast<u32>(pool_sizes.size()),
        .pPoolSizes = pool_sizes.data(),
    });
}

void OpticalFlowFrameGen::CreateShaders(const Device& device) {
    m_downsample_shader = BuildShader(device, FRAME_GEN_LUMA_DOWNSAMPLE_COMP_SPV);
    m_search_shader = BuildShader(device, FRAME_GEN_FLOW_SEARCH_COMP_SPV);
}

void OpticalFlowFrameGen::CreatePass(const Device& device, Pass& pass, std::span<const u32> code,
                                     std::span<const VkDescriptorType> bindings, u32 push_size) {
    pass.shader = BuildShader(device, code);
    pass.set_layout = CreateSetLayout(device, bindings);
    pass.pipeline_layout = CreateComputePipelineLayout(device, pass.set_layout, push_size);
    pass.pipeline = CreateComputePipeline(device, pass.pipeline_layout, pass.shader);
}

void OpticalFlowFrameGen::CreatePipelines(const Device& device) {
    m_downsample_desc_layout = CreateComputeSetLayout(device, 1);
    m_downsample_pipe_layout = CreateComputePipelineLayout(device, m_downsample_desc_layout,
                                                           sizeof(DownsamplePushConstants));
    m_downsample_pipeline =
        CreateComputePipeline(device, m_downsample_pipe_layout, m_downsample_shader);

    m_search_desc_layout = CreateComputeSetLayout(device, 3);
    m_search_pipe_layout = CreateComputePipelineLayout(device, m_search_desc_layout,
                                                       sizeof(SearchPushConstants));
    m_search_pipeline = CreateComputePipeline(device, m_search_pipe_layout, m_search_shader);

    CreatePass(device, m_interp, FRAME_GEN_INTERPOLATION_COMP_SPV, INTERP_BINDINGS,
               sizeof(InterpPushConstants));
    CreatePass(device, m_game_pass, FRAME_GEN_GAME_MOTION_COMP_SPV, GAME_MOTION_BINDINGS,
               sizeof(GameMotionPushConstants));
    CreatePass(device, m_splat, FRAME_GEN_SPLAT_COMP_SPV, SPLAT_BINDINGS,
               sizeof(SplatPushConstants));
    CreatePass(device, m_static, FRAME_GEN_STATIC_COMP_SPV, STATIC_BINDINGS,
               sizeof(StaticPushConstants));

    std::vector<VkDescriptorSetLayout> downsample_layouts(2 * FLOW_LEVELS,
                                                          *m_downsample_desc_layout);
    std::vector<VkDescriptorSetLayout> search_layouts(2 * FLOW_LEVELS, *m_search_desc_layout);
    m_downsample_desc_sets = CreateWrappedDescriptorSets(m_desc_pool, downsample_layouts);
    m_search_desc_sets = CreateWrappedDescriptorSets(m_desc_pool, search_layouts);
}

void OpticalFlowFrameGen::EnsureDescriptorAllocators(const Device& device, Scheduler& scheduler) {
    if (m_pass_pool) {
        return;
    }
    m_pass_pool.emplace(device, scheduler);
    const auto allocator = [&](Pass& pass, u32 textures, u32 images) {
        pass.allocator = m_pass_pool->Allocator(
            device, scheduler, *pass.set_layout,
            DescriptorBankInfo{.textures = textures, .images = images});
    };
    allocator(m_interp, 7, 2);
    allocator(m_game_pass, 2, 2);
    allocator(m_splat, 2, 2);
    allocator(m_static, 1, 2);
}

void OpticalFlowFrameGen::WriteFlowDescriptors(const Device& device) {
    std::vector<VkDescriptorImageInfo> image_infos;
    image_infos.reserve(2 * 2 * 4 * FLOW_LEVELS);
    std::vector<VkWriteDescriptorSet> updates;
    const auto storage = [&](VkImageView view, VkDescriptorSet set, u32 binding) {
        image_infos.push_back(VkDescriptorImageInfo{
            .sampler = VK_NULL_HANDLE,
            .imageView = view,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
        });
        updates.push_back(VkWriteDescriptorSet{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .pNext = nullptr,
            .dstSet = set,
            .dstBinding = binding,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .pImageInfo = &image_infos.back(),
            .pBufferInfo = nullptr,
            .pTexelBufferView = nullptr,
        });
    };
    const auto sampled = [&](VkImageView view, VkDescriptorSet set, u32 binding) {
        updates.push_back(
            CreateWriteDescriptorSet(image_infos, *m_linear_sampler, view, set, binding));
    };
    for (u32 parity = 0; parity < 2; ++parity) {
        for (size_t level = 0; level < FLOW_LEVELS; ++level) {
            const FlowLevel& here = m_levels[level];
            const VkDescriptorSet downsample = m_downsample_desc_sets[parity * FLOW_LEVELS + level];
            sampled(level == 0 ? *m_current_view : *m_levels[level - 1].luma_view[parity],
                    downsample, 0);
            storage(*here.luma_view[parity], downsample, 1);

            const VkDescriptorSet search = m_search_desc_sets[parity * FLOW_LEVELS + level];
            sampled(*here.luma_view[parity], search, 0);
            sampled(*here.luma_view[parity ^ 1], search, 1);
            // The coarsest level has no coarser motion; it binds the finest, which it never reads.
            sampled(level + 1 < FLOW_LEVELS ? *m_levels[level + 1].motion_view
                                            : *m_levels[0].motion_view,
                    search, 2);
            storage(*here.motion_view, search, 3);
        }
    }
    device.GetLogical().UpdateDescriptorSets(updates, {});
}

VkDescriptorSet OpticalFlowFrameGen::WriteGameMotionSet(const Device& device,
                                                        const OpticalFlowGameMotion& game,
                                                        u32 parity) {
    SetWriter writer{m_game_pass.allocator.Commit()};
    writer.Sampled(*m_nearest_sampler, game.motion);
    writer.Sampled(*m_nearest_sampler, game.depth);
    writer.Storage(*m_levels[0].motion_view);
    writer.Storage(*m_depth_view[parity]);
    return writer.Write(device);
}

VkDescriptorSet OpticalFlowFrameGen::WriteStaticSet(const Device& device) {
    SetWriter writer{m_static.allocator.Commit()};
    writer.Sampled(*m_nearest_sampler, *m_current_view);
    writer.Storage(*m_static_anchor_view);
    writer.Storage(*m_static_mask_view);
    return writer.Write(device);
}

void OpticalFlowFrameGen::RecordFlow(vk::CommandBuffer cmdbuf, u32 parity, bool search) const {
    cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *m_downsample_pipeline);
    for (size_t level = 0; level < FLOW_LEVELS; ++level) {
        const VkExtent2D extent = m_levels[level].extent;
        cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, *m_downsample_pipe_layout, 0,
                                  m_downsample_desc_sets[parity * FLOW_LEVELS + level], {});
        cmdbuf.PushConstants(*m_downsample_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                             DownsamplePushConstants{
                                 .destination_width = static_cast<s32>(extent.width),
                                 .destination_height = static_cast<s32>(extent.height),
                                 .is_color = level == 0 ? 1 : 0,
                             });
        cmdbuf.Dispatch(GroupCount(extent.width), GroupCount(extent.height), 1);
        ComputeToComputeBarrier(cmdbuf);
    }
    if (!search) {
        return;
    }
    cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *m_search_pipeline);
    for (size_t level = FLOW_LEVELS; level-- > 0;) {
        const VkExtent2D extent = m_levels[level].extent;
        const bool coarsest = level + 1 == FLOW_LEVELS;
        cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, *m_search_pipe_layout, 0,
                                  m_search_desc_sets[parity * FLOW_LEVELS + level], {});
        cmdbuf.PushConstants(*m_search_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                             SearchPushConstants{
                                 .width = static_cast<s32>(extent.width),
                                 .height = static_cast<s32>(extent.height),
                                 .radius = coarsest ? COARSE_SEARCH_RADIUS : 1,
                                 .has_coarse = coarsest ? 0 : 1,
                                 .subpixel = level == 0 ? 1 : 0,
                             });
        cmdbuf.Dispatch(GroupCount(extent.width), GroupCount(extent.height), 1);
        ComputeToComputeBarrier(cmdbuf);
    }
}

void OpticalFlowFrameGen::RecordStatic(vk::CommandBuffer cmdbuf, VkDescriptorSet set,
                                       bool reset) const {
    // Dispatched alongside motion estimation with no intermediate barrier: both only read
    // m_current_image (or game inputs) and write disjoint outputs, synchronized together at the
    // end of record_motion before Generate reads them.
    cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *m_static.pipeline);
    cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, *m_static.pipeline_layout, 0, set,
                              {});
    cmdbuf.PushConstants(*m_static.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                         StaticPushConstants{
                             .width = static_cast<s32>(m_extent.width),
                             .height = static_cast<s32>(m_extent.height),
                             .reset = reset ? 1 : 0,
                             .tonemap = m_format == VK_FORMAT_R16G16B16A16_SFLOAT ? 1 : 0,
                         });
    cmdbuf.Dispatch(GroupCount(m_extent.width), GroupCount(m_extent.height), 1);
}

void OpticalFlowFrameGen::Process(const Device& device, Scheduler& scheduler, VkImage current_frame,
                                  VkImageView, u64 frame_count, const OpticalFlowGameMotion* game) {
    EnsureDescriptorAllocators(device, scheduler);
    if (frame_count == 0) {
        m_has_history = false;
        m_flow_valid = false;
    }
    if (m_has_history && frame_count == m_last_frame_count) {
        return;
    }
    const u32 parity = m_parity;
    m_parity ^= 1;

    const VkDescriptorSet static_set = WriteStaticSet(device);
    VkDescriptorSet game_set = VK_NULL_HANDLE;
    GameMotionPushConstants game_constants{};
    if (game) {
        game_set = WriteGameMotionSet(device, *game, parity);
        // The game's image region in the motion image's pixels (half the frame's).
        const VkExtent2D motion_extent = m_levels[0].extent;
        const float to_motion_x =
            static_cast<float>(motion_extent.width) / static_cast<float>(m_extent.width);
        const float to_motion_y =
            static_cast<float>(motion_extent.height) / static_cast<float>(m_extent.height);
        game_constants = GameMotionPushConstants{
            .screen_x = static_cast<float>(game->screen.offset.x) * to_motion_x,
            .screen_y = static_cast<float>(game->screen.offset.y) * to_motion_y,
            .screen_w = static_cast<float>(game->screen.extent.width) * to_motion_x,
            .screen_h = static_cast<float>(game->screen.extent.height) * to_motion_y,
            .crop_x = game->crop[0],
            .crop_y = game->crop[1],
            .crop_w = game->crop[2] - game->crop[0],
            .crop_h = game->crop[3] - game->crop[1],
            .motion_scale_x = game->motion_scale[0],
            .motion_scale_y = game->motion_scale[1],
            .width = static_cast<s32>(motion_extent.width),
            .height = static_cast<s32>(motion_extent.height),
            .render_width = static_cast<s32>(game->render_size.width),
            .render_height = static_cast<s32>(game->render_size.height),
            .depth_inverted = game->depth_inverted ? 1 : 0,
        };
    }
    // The motion: from the game's vectors and depth, or searched for in the luma pyramid.
    const auto record_motion = [this, parity, game_set, game_constants](vk::CommandBuffer cmdbuf,
                                                                        bool search) {
        if (game_set == VK_NULL_HANDLE) {
            RecordFlow(cmdbuf, parity, search);
            return;
        }
        cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *m_game_pass.pipeline);
        cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE,
                                  *m_game_pass.pipeline_layout, 0, game_set, {});
        cmdbuf.PushConstants(*m_game_pass.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                             game_constants);
        cmdbuf.Dispatch(GroupCount(static_cast<u32>(game_constants.width)),
                        GroupCount(static_cast<u32>(game_constants.height)), 1);
        ComputeToComputeBarrier(cmdbuf);
    };

    if (!m_has_history) {
        // First frame: populate history, the current-frame copy and this frame's motion inputs
        // (its luma pyramid, or with the game's motion its depth).
        scheduler.Record([this, current_frame, static_set, record_motion](vk::CommandBuffer cmdbuf) {
            CopyImageToTwo(cmdbuf, current_frame, *m_history_image, *m_current_image, m_extent);
            // Generated frames of the last frames before a restart may still read these.
            std::vector<VkImageMemoryBarrier> barriers;
            const auto discard = [&](const vk::Image& image) {
                barriers.push_back(MakeBarrier(*image, 0, VK_ACCESS_SHADER_WRITE_BIT,
                                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL));
            };
            for (const FlowLevel& level : m_levels) {
                discard(level.luma[0]);
                discard(level.luma[1]);
                discard(level.motion);
            }
            discard(m_depth[0]);
            discard(m_depth[1]);
            discard(m_splat_key);
            discard(m_splat_motion);
            discard(m_static_anchor);
            discard(m_static_mask);
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                       VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, {}, {}, barriers);
            RecordStatic(cmdbuf, static_set, true);
            record_motion(cmdbuf, false);
        });
        m_has_history = true;
        m_last_frame_count = frame_count;
        m_game_motion = game != nullptr;
        m_motion_parity = parity;
        return;
    }
    m_last_frame_count = frame_count;

    scheduler.Record([this, current_frame, static_set, record_motion](vk::CommandBuffer cmdbuf) {
        CopyImageToImage(cmdbuf, *m_current_image, *m_history_image, m_extent);
        CopyImageToImage(cmdbuf, current_frame, *m_current_image, m_extent);
        // Ensure prior generated frames finished reading static mask, motion, and depth before
        // overwriting them; RecordStatic and record_motion then run concurrently.
        ComputeToComputeBarrier(cmdbuf);
        RecordStatic(cmdbuf, static_set, false);
        record_motion(cmdbuf, true);
    });

    m_flow_valid = true;
    m_game_motion = game != nullptr;
    m_motion_parity = parity;
}

void OpticalFlowFrameGen::Generate(const Device& device, Scheduler& scheduler, VkImage destination,
                                   VkImageView destination_storage_view, float blend_factor) {
    if (!m_has_history || !m_flow_valid) {
        return;
    }
    const VkImageView current_depth = *m_depth_view[m_motion_parity];
    const VkImageView previous_depth = *m_depth_view[m_motion_parity ^ 1];

    SetWriter interp{m_interp.allocator.Commit()};
    interp.Sampled(*m_linear_sampler, *m_current_view);
    interp.Sampled(*m_linear_sampler, *m_history_view);
    interp.Sampled(*m_linear_sampler, *m_levels[0].motion_view);
    interp.Storage(destination_storage_view);
    interp.Storage(*m_splat_key_view);
    interp.Sampled(*m_nearest_sampler, *m_splat_motion_view);
    interp.Sampled(*m_nearest_sampler, current_depth);
    interp.Sampled(*m_nearest_sampler, previous_depth);
    interp.Sampled(*m_nearest_sampler, *m_static_mask_view);
    const VkDescriptorSet interp_set = interp.Write(device);

    VkDescriptorSet splat_set = VK_NULL_HANDLE;
    if (m_game_motion) {
        SetWriter splat{m_splat.allocator.Commit()};
        splat.Sampled(*m_nearest_sampler, *m_levels[0].motion_view);
        splat.Sampled(*m_nearest_sampler, current_depth);
        splat.Storage(*m_splat_key_view);
        splat.Storage(*m_splat_motion_view);
        splat_set = splat.Write(device);
    }

    // Interpolation dispatches at full resolution
    const u32 out_w = m_extent.width;
    const u32 out_h = m_extent.height;
    const VkExtent2D motion_extent = m_levels[0].extent;
    const InterpPushConstants constants{
        .inv_render_w = 1.0f / static_cast<float>(out_w),
        .inv_render_h = 1.0f / static_cast<float>(out_h),
        .render_w = static_cast<float>(out_w),
        .render_h = static_cast<float>(out_h),
        .motion_w = static_cast<float>(motion_extent.width),
        .motion_h = static_cast<float>(motion_extent.height),
        .blend_factor = blend_factor,
        .game_motion = m_game_motion ? 1 : 0,
    };

    scheduler.Record([this, constants, out_w, out_h, interp_set, splat_set, motion_extent,
                      destination](vk::CommandBuffer cmdbuf) {
        if (splat_set != VK_NULL_HANDLE) {
            // Each generated frame splats at its own time into a cleared image; the last one may
            // still be reading it.
            const VkImage key = *m_splat_key;
            const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            cmdbuf.PipelineBarrier(
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                MakeBarrier(key, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                            VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
                            VK_IMAGE_LAYOUT_GENERAL));
            cmdbuf.ClearColorImage(key, VK_IMAGE_LAYOUT_GENERAL, VkClearColorValue{}, range);
            cmdbuf.PipelineBarrier(
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                MakeBarrier(key, VK_ACCESS_TRANSFER_WRITE_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL));
            cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *m_splat.pipeline);
            cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, *m_splat.pipeline_layout, 0,
                                      splat_set, {});
            for (s32 pass_index = 0; pass_index < 2; ++pass_index) {
                cmdbuf.PushConstants(*m_splat.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                     SplatPushConstants{
                                         .width = static_cast<s32>(motion_extent.width),
                                         .height = static_cast<s32>(motion_extent.height),
                                         .to_current = 1.0f - constants.blend_factor,
                                         .pass_index = pass_index,
                                     });
                cmdbuf.Dispatch(GroupCount(motion_extent.width), GroupCount(motion_extent.height),
                                1);
                ComputeToComputeBarrier(cmdbuf);
            }
        }
        DiscardForComputeWrite(cmdbuf, destination);
        cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *m_interp.pipeline);
        cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, *m_interp.pipeline_layout, 0,
                                  interp_set, {});
        cmdbuf.PushConstants(*m_interp.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, constants);
        cmdbuf.Dispatch(GroupCount(out_w), GroupCount(out_h), 1);
    });
}

} // namespace Vulkan
