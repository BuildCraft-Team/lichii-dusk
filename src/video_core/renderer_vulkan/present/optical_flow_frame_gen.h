// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <optional>
#include <span>
#include <vector>

#include "common/common_types.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;
class Scheduler;

/// The game's own motion for a frame (FrameGenGameInputs) and where its image lies in the
/// presented frame.
struct OpticalFlowGameMotion {
    VkImageView motion{}; ///< R16G16_SFLOAT; the region [0, render_size) holds the vectors
    VkImageView depth{};  ///< Guest depth aspect (polarity via depth_inverted)
    VkExtent2D render_size{};
    /// Turns a motion vector into a UV offset to the previous frame.
    std::array<f32, 2> motion_scale{};
    VkRect2D screen{};    ///< In the presented frame's pixels
    /// The part of the game's image shown there: left, top, right, bottom in its UV.
    std::array<f32, 4> crop{};
    bool depth_inverted{true}; ///< True when larger depth is nearer (reversed Z)
};

/// Frame generation from the frames alone or with the game's motion. Without it, coarse-to-fine
/// block matching on a luma pyramid finds per-pixel motion between the last two frames (at half
/// resolution, tracking camera pans up to 192 pixels per frame). With it (The Duskbloods), its
/// motion vectors and depth give that motion, and the depth decides what each frame shows where
/// something moves over something else. Bilateral interpolation warps both frames along it.
class OpticalFlowFrameGen {
public:
    /// Returns true if the Vulkan device supports the storage image features and formats required
    /// by OpticalFlowFrameGen (R32_UINT storage atomics and extended storage image formats).
    [[nodiscard]] static bool IsSupported(const Device& device);

    explicit OpticalFlowFrameGen(const Device& device, MemoryAllocator& memory_allocator,
                                 VkExtent2D extent, VkFormat format);
    ~OpticalFlowFrameGen();

    /// game: the game's motion for this frame, or null to search for it. Switching between the
    /// two needs a frame_count of 0 (history restarts).
    void Process(const Device& device, Scheduler& scheduler, VkImage current_frame,
                 VkImageView current_view, u64 frame_count, const OpticalFlowGameMotion* game);

    void Generate(const Device& device, Scheduler& scheduler, VkImage destination,
                  VkImageView destination_storage_view, float blend_factor);

    [[nodiscard]] bool IsReady() const {
        return m_initialized && m_has_history && m_flow_valid;
    }

private:
    void CreateResources(const Device& device);
    void CreateShaders(const Device& device);
    void CreatePipelines(const Device& device);
    void WriteFlowDescriptors(const Device& device);
    void EnsureDescriptorAllocators(const Device& device, Scheduler& scheduler);
    void RecordFlow(vk::CommandBuffer cmdbuf, u32 parity, bool search) const;
    void RecordStatic(vk::CommandBuffer cmdbuf, VkDescriptorSet set, bool reset) const;
    [[nodiscard]] VkDescriptorSet WriteGameMotionSet(const Device& device,
                                                     const OpticalFlowGameMotion& game,
                                                     u32 parity);
    [[nodiscard]] VkDescriptorSet WriteStaticSet(const Device& device);

    static constexpr size_t FLOW_LEVELS = 5;

    /// One pyramid level: luma of the two most recent frames (indexed by parity) and the motion
    /// found at this level, in this level's pixels.
    struct FlowLevel {
        VkExtent2D extent{};
        std::array<vk::Image, 2> luma;
        std::array<vk::ImageView, 2> luma_view;
        vk::Image motion;
        vk::ImageView motion_view;
    };

    /// A compute pass of the game motion path, with a descriptor set written each use.
    struct Pass {
        vk::ShaderModule shader;
        vk::DescriptorSetLayout set_layout;
        vk::PipelineLayout pipeline_layout;
        vk::Pipeline pipeline;
        DescriptorAllocator allocator;
    };

    void CreatePass(const Device& device, Pass& pass, std::span<const u32> code,
                    std::span<const VkDescriptorType> bindings, u32 push_size);

    MemoryAllocator& m_allocator;
    VkExtent2D m_extent;
    VkFormat m_format;

    vk::Sampler m_linear_sampler;
    vk::Sampler m_nearest_sampler;
    vk::ShaderModule m_downsample_shader;
    vk::ShaderModule m_search_shader;

    vk::DescriptorSetLayout m_downsample_desc_layout;
    vk::PipelineLayout m_downsample_pipe_layout;
    vk::Pipeline m_downsample_pipeline;

    vk::DescriptorSetLayout m_search_desc_layout;
    vk::PipelineLayout m_search_pipe_layout;
    vk::Pipeline m_search_pipeline;

    /// Before the passes: their descriptor allocators must go first.
    std::optional<DescriptorPool> m_pass_pool;
    Pass m_interp;
    Pass m_game_pass;
    Pass m_splat;
    Pass m_static;

    vk::DescriptorPool m_desc_pool;
    /// Indexed by parity * FLOW_LEVELS + level.
    vk::DescriptorSets m_downsample_desc_sets;
    vk::DescriptorSets m_search_desc_sets;
    std::array<FlowLevel, FLOW_LEVELS> m_levels;
    u32 m_parity{};

    // History and motion vector images
    vk::Image m_history_image;
    vk::ImageView m_history_view;

    // Store the last current-frame view for descriptor caching
    vk::Image m_current_image;
    vk::ImageView m_current_view;

    /// The depth at the finest motion level of the last two frames (game motion), by parity.
    std::array<vk::Image, 2> m_depth;
    std::array<vk::ImageView, 2> m_depth_view;
    /// The motion moved to a generated frame's time, and the depth that won each pixel.
    vk::Image m_splat_key;
    vk::ImageView m_splat_key_view;
    vk::Image m_splat_motion;
    vk::ImageView m_splat_motion_view;
    /// Per pixel, the colour it keeps and for how many frames (frame_gen_static.comp), plus its
    /// compact 1-byte static flag read by frame_gen_interpolation.comp.
    vk::Image m_static_anchor;
    vk::ImageView m_static_anchor_view;
    vk::Image m_static_mask;
    vk::ImageView m_static_mask_view;

    bool m_initialized{};
    bool m_has_history{};

    // Duplicate-frame detection: skip optical flow when the frame hasn't changed
    u64 m_last_frame_count{};
    bool m_flow_valid{};
    /// The last frame's motion came from the game, written with this parity.
    bool m_game_motion{};
    u32 m_motion_parity{};
};

} // namespace Vulkan
