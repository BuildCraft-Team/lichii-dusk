// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// AMD FSR Frame Generation (FidelityFX SDK 2.4, Vulkan).
//
// AMD's frame generation swapchain replaces the emulator's swapchain on Windows: it presents each
// real game frame plus one generated frame in between, paced on its own threads. Game depth and
// motion vectors come from the live upscaler path (The Duskbloods reversed-Z DLSS replacement,
// Ocarina of Time camera/actor motion). Menus and loading screens present through it with
// generation off. On Radeon RX 9000 (FP8 capable) AMD's runtime runs FSR 4 Frame Generation; on
// other AMD, NVIDIA, and Intel GPUs it runs FSR 3.1 Frame Generation.

#pragma once

#include <array>
#include <mutex>
#include <string>
#include <vector>

#include "common/common_types.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;
class Scheduler;

namespace AmdFrameGen {

/// True when the user enabled frame generation with AMD FSR on Windows.
[[nodiscard]] bool Requested();

/// True when game motion vectors and depth should be prepared for AMD FSR frame generation.
[[nodiscard]] bool MotionWanted();

/// Total frames AMD's swapchain has been asked to generate so far this session.
[[nodiscard]] u64 GeneratedFrames();

/// True while AMD's swapchain generated frames in recent presents (false in menus/loads).
[[nodiscard]] bool GeneratingNow();

/// True while AMD's frame generation swapchain is active.
[[nodiscard]] bool SwapchainActive();

/// Active FidelityFX frame generation version string (e.g. "4.0.2" or "3.1.5"), or empty.
[[nodiscard]] std::string ActiveVersion();

/// Human-readable reason why AMD FSR frame generation did not activate, if any.
[[nodiscard]] std::string UnavailableReason();

/// Creates AMD's frame generation swapchain in place of vkCreateSwapchainKHR. Returns
/// VK_NULL_HANDLE on failure so the caller can fall back to a regular swapchain.
[[nodiscard]] VkSwapchainKHR CreateSwapchain(const Device& device, std::mutex& submit_mutex,
                                             const VkSwapchainCreateInfoKHR& create_info);

/// Waits for AMD's in-flight presents, then destroys the swapchain and its contexts.
void DestroySwapchain(const Device& device, VkSwapchainKHR swapchain);

/// Waits for AMD's in-flight presents before idling the device or recreating the swapchain.
void WaitForPresents();

/// Destroys remaining contexts and releases the FFX runtime on renderer shutdown.
void Shutdown();

[[nodiscard]] std::vector<VkImage> GetImages(const Device& device, VkSwapchainKHR swapchain);

[[nodiscard]] VkResult AcquireNextImage(const Device& device, VkSwapchainKHR swapchain,
                                        VkSemaphore semaphore, u32* image_index);

void SetHdrMetadata(const Device& device, VkSwapchainKHR swapchain,
                    const VkHdrMetadataEXT& metadata);

struct PresentTarget {
    u64 frame_id{}; ///< Prepared game frame id, or 0 when no game motion (generation paused).
    VkRect2D rect{}; ///< Active game picture region inside the swapchain image.
};

/// Presents through AMD's frame generation swapchain. Must NOT be called with scheduler's
/// submit_mutex held because AMD submits to the game queue through the submit callback.
[[nodiscard]] VkResult Present(VkQueue queue, const VkPresentInfoKHR& info,
                               const PresentTarget& target);

struct PrepareImage {
    VkImage image{};
    VkFormat format{VK_FORMAT_UNDEFINED};
    VkExtent2D extent{}; ///< Backing VkImage dimensions (>= render_size).
    VkImageAspectFlags aspect{VK_IMAGE_ASPECT_COLOR_BIT};
    VkImageAspectFlags barrier_aspect{VK_IMAGE_ASPECT_COLOR_BIT};
};

struct PrepareInputs {
    PrepareImage depth;
    PrepareImage motion_vectors;
    VkExtent2D render_size{};
    /// Scale turning stored motion vectors into render-pixel offsets to the previous frame.
    std::array<f32, 2> motion_vector_scale{1.0f, 1.0f};
    std::array<f32, 2> jitter{};
    f32 frame_time_ms{16.67f};
    bool reset{};
    bool depth_inverted{};
    bool depth_infinite{};
    f32 camera_near{0.1f};
    f32 camera_far{10000.0f};
    f32 camera_fov{1.0471976f}; // 60 deg vertical FOV
    std::array<f32, 3> camera_position{0.0f, 0.0f, 0.0f};
    std::array<f32, 3> camera_up{0.0f, 1.0f, 0.0f};
    std::array<f32, 3> camera_right{1.0f, 0.0f, 0.0f};
    std::array<f32, 3> camera_forward{0.0f, 0.0f, 1.0f};
};

/// Records AMD's frame generation prepare pass (dilated depth + motion vectors) on the scheduler.
void Prepare(Scheduler& scheduler, const PrepareInputs& inputs);

/// Called on the scheduler worker in command order: returns the frame id prepared since the last
/// present, or 0 if none was prepared (menu/loading screen).
[[nodiscard]] u64 TakePreparedFrame();

} // namespace AmdFrameGen
} // namespace Vulkan
