// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <chrono>
#include <memory>
#include <mutex>

#include "common/common_types.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;
class Scheduler;

/// What the session is built with; a change rebuilds it.
struct FlyHighSettings {
    bool protect_hud{};
    bool precise_motion{};
    bool gpu_priority{};

    bool operator==(const FlyHighSettings&) const = default;
};

class FlyHighFrameGen {
public:
    static constexpr size_t MAX_GENERATIONS = 3;
    /// Ring-buffered interop slots so FRAMES_AHEAD=2 pipelining never races on shared buffers or
    /// binary semaphores between Host GPU reads and FlyHigh's separate Vulkan device writes.
    static constexpr size_t INTEROP_SLOTS = 3;

    /// Shared with FrameGen so detached teardown after a >5s timeout never touches a destroyed
    /// VkDevice / DeviceDispatch if the renderer already shut down.
    struct DeviceLifetime {
        std::mutex mutex;
        bool alive{true};
    };

    /// Throws std::runtime_error with the reason when FlyHigh can't run on this device.
    explicit FlyHighFrameGen(const Device& device, MemoryAllocator& memory_allocator,
                             VkExtent2D extent, VkFormat format, FlyHighSettings settings,
                             std::shared_ptr<DeviceLifetime> device_lifetime = nullptr);
    ~FlyHighFrameGen();

    FlyHighFrameGen(const FlyHighFrameGen&) = delete;
    FlyHighFrameGen& operator=(const FlyHighFrameGen&) = delete;

    /// Hands the frame in source (GENERAL layout) to FlyHigh and asks for `generations`
    /// in-betweens of it and the frame before. Returns how many it made: 0 while FlyHigh is late.
    /// Throws std::runtime_error once it fails or stays late.
    [[nodiscard]] size_t Process(Scheduler& scheduler, VkImage source, size_t generations);

    /// Copies in-between `generation` into destination, left in GENERAL layout. Returns the binary
    /// semaphore the caller's Flush must wait on (VK_NULL_HANDLE on CPU staging).
    [[nodiscard]] VkSemaphore Generate(Scheduler& scheduler, VkImage destination,
                                       size_t generation);

    /// Records the scheduler submission tick of the Flush that consumed Generate's semaphore.
    void NoteSubmittedTick(u64 tick);

    /// The next Process starts a new history, as after a seek (frame generation paused).
    void Reset();
private:
    struct Worker;
    struct Interop;

    /// Sets up zero-copy frames through Vulkan; throws std::runtime_error with the reason when
    /// this device or library can't.
    void StartInterop(const Device& device, bool engine_interop,
                      const std::array<u8, VK_UUID_SIZE>& engine_uuid,
                      std::shared_ptr<DeviceLifetime> device_lifetime);

    VkExtent2D extent;
    VkDeviceSize buffer_size{};

    vk::Image staging;
    vk::Buffer readback;
    std::array<vk::Buffer, MAX_GENERATIONS> uploads;
    std::shared_ptr<Interop> interop;
    bool generated_once{};
    bool reset_pending{};
    u32 late_frames{};
    std::chrono::steady_clock::time_point late_since{};
    std::chrono::steady_clock::time_point late_logged{};
    std::shared_ptr<Worker> worker;
};

} // namespace Vulkan
