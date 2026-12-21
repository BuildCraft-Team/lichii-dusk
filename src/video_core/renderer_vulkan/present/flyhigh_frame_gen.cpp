// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <future>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "common/fs/path_util.h"
#include "common/logging.h"
#include "common/scope_exit.h"
#include "video_core/frame_gen/flyhigh_library.h"
#include "video_core/renderer_vulkan/present/flyhigh_frame_gen.h"
#include "video_core/renderer_vulkan/present/util.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/vulkan_common/vulkan_device.h"

namespace Vulkan {

namespace {

/// Engine creation, warm-up and the first-run kernel autotune: seconds on mid-range GPUs.
constexpr auto START_DEADLINE = std::chrono::seconds{15};
/// FlyHigh gives up only when it stays late this long, over at least this many frames.
constexpr auto LATE_LIMIT = std::chrono::seconds{3};
constexpr u32 LATE_LIMIT_FRAMES = 10;

[[noreturn]] void Fail(const std::string& what) {
    throw std::runtime_error(what);
}

const VideoCore::FrameGen::FlyHighLibrary& RequireLibrary() {
    const auto* library = VideoCore::FrameGen::LoadFlyHighLibrary();
    if (library == nullptr) {
        Fail("the FlyHigh library is missing or too old");
    }
    return *library;
}

VkImageMemoryBarrier Transition(VkImage image, VkAccessFlags src_access, VkAccessFlags dst_access,
                                VkImageLayout old_layout, VkImageLayout new_layout) {
    return VkImageMemoryBarrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = src_access,
        .dstAccessMask = dst_access,
        .oldLayout = old_layout,
        .newLayout = new_layout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange{
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
    };
}

VkBufferMemoryBarrier BufferBarrier(VkBuffer buffer, VkAccessFlags src_access,
                                    VkAccessFlags dst_access, u32 src_family, u32 dst_family) {
    return VkBufferMemoryBarrier{
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = src_access,
        .dstAccessMask = dst_access,
        .srcQueueFamilyIndex = src_family,
        .dstQueueFamilyIndex = dst_family,
        .buffer = buffer,
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    };
}

VkImageBlit WholeBlit(VkExtent2D extent) {
    const VkImageSubresourceLayers layers{
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .mipLevel = 0,
        .baseArrayLayer = 0,
        .layerCount = 1,
    };
    const VkOffset3D corner{static_cast<s32>(extent.width), static_cast<s32>(extent.height), 1};
    return VkImageBlit{
        .srcSubresource = layers,
        .srcOffsets = {{0, 0, 0}, corner},
        .dstSubresource = layers,
        .dstOffsets = {{0, 0, 0}, corner},
    };
}

/// row_length in pixels; 0 = tightly packed.
VkBufferImageCopy RowsCopy(VkExtent2D extent, u32 row_length = 0) {
    return VkBufferImageCopy{
        .bufferOffset = 0,
        .bufferRowLength = row_length,
        .bufferImageHeight = 0,
        .imageSubresource{
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
        .imageOffset = {},
        .imageExtent = {extent.width, extent.height, 1},
    };
}

bool IsSrgb(VkFormat format) {
    return format == VK_FORMAT_B8G8R8A8_SRGB || format == VK_FORMAT_R8G8B8A8_SRGB ||
           format == VK_FORMAT_A8B8G8R8_SRGB_PACK32;
}

} // Anonymous namespace

struct FlyHighFrameGen::Worker {
    struct Engine {
        const VideoCore::FrameGen::FlyHighLibrary& fh = RequireLibrary();
        // Declared before FlyHigh handles and released only after DropInterop() and
        // fh_*_destroy() finish so exported host Vulkan memory/buffers/semaphores outlive
        // FlyHigh's imported handles even if teardown times out on a detached worker.
        std::shared_ptr<Interop> host_interop;
        FhEngine* engine{};
        FhModel* model{};
        FhStream* stream{};
        // Vulkan interop: the host's ring-buffered buffers and semaphores as the engine imported them.
        struct ImportedSlot {
            FhVkBuffer* input{};
            std::array<FhVkBuffer*, MAX_GENERATIONS> outputs{};
            FhVkSemaphore* input_ready{};
            std::array<FhVkSemaphore*, MAX_GENERATIONS> outputs_ready{};
        };
        std::array<ImportedSlot, INTEROP_SLOTS> slots{};
        u32 pitch{};
        bool gpu_priority{};
        std::chrono::steady_clock::time_point start{std::chrono::steady_clock::now()};

        ~Engine() {
            DropInterop();
            if (stream) {
                fh.fh_stream_destroy(stream);
            }
            if (model) {
                fh.fh_model_destroy(model);
            }
            if (engine) {
                fh.fh_engine_destroy(engine);
            }
            if (gpu_priority) {
                fh.fh_set_gpu_priority(0);
            }
            host_interop.reset();
        }

        void Check(int result, const char* call) const {
            if (result < 0) {
                Fail(fmt::format("{} failed: {}", call, fh.LastError()));
            }
        }

        /// Semaphores first: destroying one waits for the engine's queue, which may still copy.
        void DropInterop() {
            for (ImportedSlot& imported : slots) {
                for (FhVkSemaphore*& semaphore : imported.outputs_ready) {
                    if (semaphore) {
                        fh.fh_vk_semaphore_destroy(std::exchange(semaphore, nullptr));
                    }
                }
                if (imported.input_ready) {
                    fh.fh_vk_semaphore_destroy(std::exchange(imported.input_ready, nullptr));
                }
            }
            for (ImportedSlot& imported : slots) {
                for (FhVkBuffer*& buffer : imported.outputs) {
                    if (buffer) {
                        fh.fh_vk_buffer_destroy(std::exchange(buffer, nullptr));
                    }
                }
                if (imported.input) {
                    fh.fh_vk_buffer_destroy(std::exchange(imported.input, nullptr));
                }
            }
        }
    };

    /// What a frame's job made: in-betweens, its interop ring slot, and with CPU staging their bytes.
    struct Outcome {
        size_t made{};
        size_t slot_index{};
        bool drain_signaled{};
        std::array<std::vector<u8>, MAX_GENERATIONS> frames;
    };

    std::mutex mutex;
    std::condition_variable ready;
    std::condition_variable finished_cv;
    std::packaged_task<void(Engine&)> pending;
    bool stopped{};
    bool finished{};
    std::atomic_bool owns_slot{};
    /// A frame's job that missed its deadline: the engine is busy until it ends (presenter only).
    std::future<Outcome> late;
    inline static std::atomic_uint running{};

    void ReleaseSlot() noexcept {
        if (owns_slot.exchange(false, std::memory_order_acq_rel)) {
            running.fetch_sub(1, std::memory_order_relaxed);
        }
    }

    ~Worker() {
        ReleaseSlot();
    }

    static std::shared_ptr<Worker> Start() {
        (void)RequireLibrary();
        auto worker = std::make_shared<Worker>();
        if (running.fetch_add(1, std::memory_order_relaxed) >= 2) {
            running.fetch_sub(1, std::memory_order_relaxed);
            Fail("two FlyHigh workers are still running");
        }
        worker->owns_slot.store(true, std::memory_order_release);
        std::thread([worker] {
            // Runs after `engine` is destroyed (DropInterop + fh_stream/model/engine_destroy +
            // host_interop.reset()), freeing the worker slot and unblocking StopAndWait.
            SCOPE_EXIT {
                worker->ReleaseSlot();
                {
                    std::scoped_lock lock{worker->mutex};
                    worker->finished = true;
                }
                worker->finished_cv.notify_all();
            };
            Engine engine;
            for (;;) {
                std::packaged_task<void(Engine&)> job;
                {
                    std::unique_lock lock{worker->mutex};
                    worker->ready.wait(lock, [&] { return worker->stopped || worker->pending.valid(); });
                    if (worker->stopped) {
                        return;
                    }
                    job = std::move(worker->pending);
                }
                job(engine);
            }
        }).detach();
        return worker;
    }

    /// Queues task on the engine's thread. A job queued before and not started yet is dropped.
    template<typename Task>
    auto Post(Task task) {
        using Result = std::invoke_result_t<Task, Engine&>;
        std::packaged_task<Result(Engine&)> job{std::move(task)};
        auto result = job.get_future();
        {
            std::scoped_lock lock{mutex};
            pending = std::packaged_task<void(Engine&)>{std::move(job)};
        }
        ready.notify_one();
        return result;
    }

    template<typename Task>
    auto Run(std::chrono::steady_clock::time_point deadline, Task task) {
        auto result = Post(std::move(task));
        if (result.wait_until(deadline) != std::future_status::ready) {
            Fail("the FlyHigh engine did not finish before the deadline");
        }
        return result.get();
    }

    void Stop() {
        std::packaged_task<void(Engine&)> dropped;
        {
            std::scoped_lock lock{mutex};
            stopped = true;
            dropped = std::move(pending);
        }
        ready.notify_one();
    }

    bool StopAndWait(std::chrono::steady_clock::duration timeout) {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        std::packaged_task<void(Engine&)> dropped;
        std::unique_lock lock{mutex};
        stopped = true;
        dropped = std::move(pending);
        ready.notify_one();
        lock.unlock();
        dropped = {};
        lock.lock();
        return finished_cv.wait_until(lock, deadline, [&] { return finished; });
    }
};

/// Zero-copy frames: ring-buffered buffers and binary semaphores this device exports and FlyHigh
/// imports so pipelined frames (FRAMES_AHEAD=2) never race on shared buffers or binary semaphores.
struct FlyHighFrameGen::Interop {
    using RawBuffer = vk::Handle<VkBuffer, VkDevice, vk::DeviceDispatch>;

    struct Slot {
        // Memory before buffers: members go in reverse, so each buffer goes before its memory.
        std::array<vk::DeviceMemory, 1 + MAX_GENERATIONS> memory;
        /// [0] the source frame, [1 + i] in-between i.
        std::array<RawBuffer, 1 + MAX_GENERATIONS> buffers;
        vk::Semaphore input_ready;
        std::array<vk::Semaphore, MAX_GENERATIONS> outputs_ready;
        /// FlyHigh's copy out or fh_vk_signal signaled it and no host submission waited yet.
        std::array<bool, MAX_GENERATIONS> signaled{};
        /// Highest Host scheduler tick touching this slot (input submit, output read, or drain).
        u64 host_read_tick{};
        /// True once buffers[0] has been released to VK_QUEUE_FAMILY_EXTERNAL.
        bool input_external{};
    };

    std::shared_ptr<DeviceLifetime> device_lifetime;
    u32 pitch{};
    u32 family{};
    size_t cursor{};
    size_t active_slot{};
    std::array<Slot, INTEROP_SLOTS> slots;

    ~Interop() {
        const auto teardown_slot = [](Slot& slot, bool device_alive) {
            if (device_alive) {
                for (vk::Semaphore& sem : slot.outputs_ready) {
                    sem.reset();
                }
                slot.input_ready.reset();
                for (RawBuffer& buf : slot.buffers) {
                    buf.reset();
                }
                for (vk::DeviceMemory& mem : slot.memory) {
                    mem.reset();
                }
            } else {
#ifndef __ANDROID__
                for (vk::Semaphore& sem : slot.outputs_ready) {
                    (void)sem.release();
                }
                (void)slot.input_ready.release();
                for (RawBuffer& buf : slot.buffers) {
                    (void)buf.release();
                }
                for (vk::DeviceMemory& mem : slot.memory) {
                    (void)mem.release();
                }
#endif
            }
        };
        if (device_lifetime) {
            std::scoped_lock lock{device_lifetime->mutex};
            for (Slot& slot : slots) {
                teardown_slot(slot, device_lifetime->alive);
            }
        } else {
            for (Slot& slot : slots) {
                teardown_slot(slot, true);
            }
        }
    }
};

FlyHighFrameGen::FlyHighFrameGen(const Device& device, MemoryAllocator& memory_allocator,
                                 VkExtent2D extent_, VkFormat format, FlyHighSettings settings,
                                 std::shared_ptr<DeviceLifetime> device_lifetime)
    : extent{extent_} {
    if (!VideoCore::FrameGen::FlyHighModelInstalled()) {
        Fail("the FlyHigh model is not installed");
    }

    const VkFormat rgba_format =
        IsSrgb(format) ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
    constexpr auto blit_features = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
    const auto physical = device.GetPhysical();
    const auto present_features = physical.GetFormatProperties(format).optimalTilingFeatures;
    const auto rgba_features = physical.GetFormatProperties(rgba_format).optimalTilingFeatures;
    if ((present_features & rgba_features & blit_features) != blit_features) {
        Fail("this device can't blit between the present format and RGBA8");
    }
    const std::string adapter =
        fmt::format("{:04x}:{:04x}", device.GetVendorID(), device.GetDeviceID());
    const auto tune_dir = Common::FS::PathToUTF8String(VideoCore::FrameGen::FlyHighTuneDir());
    const auto model_dir = Common::FS::PathToUTF8String(VideoCore::FrameGen::FlyHighModelDir());
    struct Started {
        std::string info;
        bool interop{};
        std::array<u8, VK_UUID_SIZE> uuid{};
    };
    const auto init =
        [adapter, tune_dir, model_dir, extent = extent, settings](Worker::Engine& state) {
            const auto& fh = state.fh;
            FhEngineOptions options{};
            state.Check(fh.fh_engine_options_init(&options, sizeof(options)),
                        "fh_engine_options_init");
            options.backend = 1;
            options.adapter = adapter.c_str();
            options.tune_cache = tune_dir.c_str();
            state.engine = fh.fh_engine_create(&options);
            if (!state.engine) {
                Fail(fmt::format("no FlyHigh engine on {}: {}", adapter, fh.LastError()));
            }
            if (settings.gpu_priority) {
                const int raised = fh.fh_set_gpu_priority(1);
                if (raised < 0) {
                    LOG_WARNING(Render_Vulkan, "FlyHigh could not raise the GPU priority: {}",
                                fh.LastError());
                } else if (raised == 0) {
                    LOG_INFO(Render_Vulkan, "FlyHigh GPU priority is only available on Windows");
                } else {
                    state.gpu_priority = true;
                }
            }
            state.model = fh.fh_model_load(model_dir.c_str());
            if (!state.model) {
                Fail(fmt::format("the model did not load: {}", fh.LastError()));
            }
            FhSessionOptions session{};
            state.Check(fh.fh_session_options_init(&session, sizeof(session), extent.width,
                                                   extent.height),
                        "fh_session_options_init");
            session.keep_static = settings.protect_hud ? 1 : 0;
            session.precise_motion = settings.precise_motion ? 1 : 0;
            FhStreamOptions stream{};
            state.Check(fh.fh_stream_options_init(&stream, sizeof(stream)),
                        "fh_stream_options_init");
            stream.outputs = static_cast<u32>(MAX_GENERATIONS);
            state.stream = fh.fh_stream_create(state.engine, state.model, &session, &stream);
            if (!state.stream) {
                Fail(fmt::format("no FlyHigh stream at {}x{}: {}", extent.width, extent.height,
                                 fh.LastError()));
            }
            state.Check(fh.fh_stream_warm_up(state.stream, state.engine), "fh_stream_warm_up");
            char info[512]{};
            fh.fh_engine_info(state.engine, info, sizeof(info));
            u32 abi_major{};
            u32 abi_minor{};
            fh.fh_abi_version(&abi_major, &abi_minor);
            Started started{.info = fmt::format("ABI {}.{}; {}", abi_major, abi_minor, info)};
            started.interop = fh.HasVulkanInterop() &&
                              fh.fh_engine_vulkan_interop(state.engine, started.uuid.data()) == 1;
            return started;
        };

    staging = memory_allocator.CreateImage(VkImageCreateInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .imageType = VK_IMAGE_TYPE_2D,
        // The network sees the bytes as they are encoded, the way it was trained.
        .format = rgba_format,
        .extent = {extent.width, extent.height, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    });

    worker = Worker::Start();
    Started started;
    std::string skipped;
    try {
        started = worker->Run(std::chrono::steady_clock::now() + START_DEADLINE, init);
        try {
            StartInterop(device, started.interop, started.uuid, std::move(device_lifetime));
        } catch (const std::runtime_error& error) {
            skipped = error.what();
        } catch (const vk::Exception& error) {
            if (error.GetResult() == VK_ERROR_DEVICE_LOST) {
                throw;
            }
            skipped = error.what();
        }
    } catch (...) {
        interop.reset();
        worker->Stop();
        throw;
    }
    if (interop) {
        LOG_INFO(Render_Vulkan, "FlyHigh Vulkan interop ({} slots) at {}x{}: {}", INTEROP_SLOTS,
                 extent.width, extent.height, started.info);
        return;
    }
    buffer_size = static_cast<VkDeviceSize>(extent.width) * extent.height * 4;
    readback = CreateWrappedBuffer(memory_allocator, buffer_size, MemoryUsage::Download);
    for (auto& upload : uploads) {
        upload = CreateWrappedBuffer(memory_allocator, buffer_size, MemoryUsage::Upload);
    }
    LOG_INFO(Render_Vulkan, "FlyHigh CPU staging at {}x{}: {}", extent.width, extent.height,
             started.info);
    LOG_INFO(Render_Vulkan, "FlyHigh Vulkan interop skipped: {}", skipped);
}

void FlyHighFrameGen::StartInterop(const Device& device, bool engine_interop,
                                   const std::array<u8, VK_UUID_SIZE>& engine_uuid,
                                   std::shared_ptr<DeviceLifetime> device_lifetime) {
#ifndef _WIN32
    (void)device;
    (void)engine_interop;
    (void)engine_uuid;
    (void)device_lifetime;
    Fail("it is only wired for Windows");
#else
    const char* const env = std::getenv("EDEN_NX2_FLYHIGH_INTEROP");
    if (env != nullptr && std::string_view{env} == "0") {
        Fail("EDEN_NX2_FLYHIGH_INTEROP=0");
    }
    const auto& fh = RequireLibrary();
    if (!fh.HasVulkanInterop()) {
        Fail("flyhigh.dll has no Vulkan interop");
    }
    if (!engine_interop) {
        Fail("the FlyHigh engine's device can't import Vulkan memory");
    }
    // vulkan_device.cpp enables both wherever the device has both.
    const auto& available = device.GetAvailableExtensions();
    if (!available.contains(VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME) ||
        !available.contains(VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME)) {
        Fail("the device lacks VK_KHR_external_memory_win32 or VK_KHR_external_semaphore_win32");
    }
    const auto& dld = device.GetDispatchLoader();
    const vk::Device& logical = device.GetLogical();
    const auto get_semaphore_handle = reinterpret_cast<PFN_vkGetSemaphoreWin32HandleKHR>(
        dld.vkGetDeviceProcAddr(*logical, "vkGetSemaphoreWin32HandleKHR"));
    if (dld.vkGetMemoryWin32HandleKHR == nullptr || get_semaphore_handle == nullptr) {
        Fail("the device did not enable its Win32 handle extensions");
    }
    VkPhysicalDeviceIDProperties id{};
    id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
    VkPhysicalDeviceProperties2 properties{};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties.pNext = &id;
    device.GetPhysical().GetProperties2(properties);
    if (!std::ranges::equal(engine_uuid, id.deviceUUID)) {
        Fail("the FlyHigh engine runs on another GPU");
    }

    // NT handles stay owned by this RAII holder until the worker finishes importing (or fails to),
    // even if worker->Run() hits START_DEADLINE while the worker is still importing.
    struct Win32Handles {
        std::vector<HANDLE> list;
        ~Win32Handles() {
            Close();
        }
        void Close() noexcept {
            for (const HANDLE handle : list) {
                CloseHandle(handle);
            }
            list.clear();
        }
    };
    auto handles = std::make_shared<Win32Handles>();

    auto shared = std::make_shared<Interop>();
    shared->device_lifetime = std::move(device_lifetime);
    shared->pitch = fh.fh_vk_row_pitch(extent.width);
    shared->family = device.GetGraphicsFamily();
    const VkDeviceSize size = VkDeviceSize{shared->pitch} * extent.height;
    const VkPhysicalDeviceMemoryProperties memory_types =
        device.GetPhysical().GetMemoryProperties().memoryProperties;

    const VkExternalMemoryBufferCreateInfo external_buffer{
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT,
    };
    const VkBufferCreateInfo buffer_ci{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &external_buffer,
        .flags = 0,
        .size = size,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    struct ExportedSlot {
        std::array<FhVkMemory, 1 + MAX_GENERATIONS> buffers{};
        intptr_t input_ready{};
        std::array<intptr_t, MAX_GENERATIONS> outputs_ready{};
    };
    const VkExportSemaphoreCreateInfo export_semaphore{
        .sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
        .pNext = nullptr,
        .handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT,
    };
    const VkSemaphoreCreateInfo semaphore_ci{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &export_semaphore,
        .flags = 0,
    };
    const auto export_handle = [&](const vk::Semaphore& semaphore) {
        const VkSemaphoreGetWin32HandleInfoKHR info{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR,
            .pNext = nullptr,
            .semaphore = *semaphore,
            .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT,
        };
        HANDLE handle{};
        vk::Check(get_semaphore_handle(*logical, &info, &handle));
        handles->list.push_back(handle);
        return reinterpret_cast<intptr_t>(handle);
    };

    std::array<ExportedSlot, INTEROP_SLOTS> exported{};
    for (size_t s = 0; s < INTEROP_SLOTS; ++s) {
        Interop::Slot& ring_slot = shared->slots[s];
        ExportedSlot& dst = exported[s];
        for (size_t i = 0; i < dst.buffers.size(); ++i) {
            VkBuffer buffer{};
            vk::Check(dld.vkCreateBuffer(*logical, &buffer_ci, nullptr, &buffer));
            ring_slot.buffers[i] = Interop::RawBuffer{buffer, *logical, dld};
            const VkMemoryRequirements requirements = logical.GetBufferMemoryRequirements(buffer);
            u32 type = VK_MAX_MEMORY_TYPES;
            for (u32 candidate = 0; candidate < memory_types.memoryTypeCount; ++candidate) {
                if ((requirements.memoryTypeBits & (1U << candidate)) != 0 &&
                    (memory_types.memoryTypes[candidate].propertyFlags &
                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
                    type = candidate;
                    break;
                }
            }
            if (type == VK_MAX_MEMORY_TYPES) {
                Fail("no device-local memory type can hold the shared buffers");
            }
            const VkMemoryDedicatedAllocateInfo dedicated{
                .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
                .pNext = nullptr,
                .image = VK_NULL_HANDLE,
                .buffer = buffer,
            };
            const VkExportMemoryAllocateInfo export_memory{
                .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
                .pNext = &dedicated,
                .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT,
            };
            ring_slot.memory[i] = logical.AllocateMemory(VkMemoryAllocateInfo{
                .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                .pNext = &export_memory,
                .allocationSize = requirements.size,
                .memoryTypeIndex = type,
            });
            vk::Check(dld.vkBindBufferMemory(*logical, buffer, *ring_slot.memory[i], 0));
            const HANDLE handle = ring_slot.memory[i].GetMemoryWin32HandleKHR();
            handles->list.push_back(handle);
            dst.buffers[i] = FhVkMemory{
                .handle = reinterpret_cast<intptr_t>(handle),
                .allocation_size = requirements.size,
                .memory_type_index = type,
            };
        }
        // Binary semaphores: the scheduler signals and waits on those only.
        ring_slot.input_ready = logical.CreateSemaphore(semaphore_ci);
        dst.input_ready = export_handle(ring_slot.input_ready);
        for (size_t i = 0; i < MAX_GENERATIONS; ++i) {
            ring_slot.outputs_ready[i] = logical.CreateSemaphore(semaphore_ci);
            dst.outputs_ready[i] = export_handle(ring_slot.outputs_ready[i]);
        }
    }

    worker->Run(std::chrono::steady_clock::now() + START_DEADLINE,
                [shared, imported_handles = std::move(handles), exported, size,
                 pitch = shared->pitch](Worker::Engine& state) {
                    SCOPE_EXIT {
                        imported_handles->Close();
                    };
                    const auto& lib = state.fh;
                    const auto import_buffer = [&](const FhVkMemory& memory) {
                        FhVkBuffer* const buffer = lib.fh_vk_buffer_import(state.engine, &memory, size);
                        if (buffer == nullptr) {
                            Fail(fmt::format("fh_vk_buffer_import failed: {}", lib.LastError()));
                        }
                        return buffer;
                    };
                    const auto import_semaphore = [&](intptr_t handle) {
                        FhVkSemaphore* const semaphore =
                            lib.fh_vk_semaphore_import(state.engine, handle, 0);
                        if (semaphore == nullptr) {
                            Fail(fmt::format("fh_vk_semaphore_import failed: {}", lib.LastError()));
                        }
                        return semaphore;
                    };
                    // Pin host Interop lifetime on the Engine before importing any handle so
                    // exported Vulkan objects always outlive FlyHigh's imported handles.
                    state.host_interop = shared;
                    try {
                        for (size_t s = 0; s < INTEROP_SLOTS; ++s) {
                            auto& dst = state.slots[s];
                            const auto& src = exported[s];
                            dst.input = import_buffer(src.buffers[0]);
                            for (size_t i = 0; i < MAX_GENERATIONS; ++i) {
                                dst.outputs[i] = import_buffer(src.buffers[1 + i]);
                            }
                            dst.input_ready = import_semaphore(src.input_ready);
                            for (size_t i = 0; i < MAX_GENERATIONS; ++i) {
                                dst.outputs_ready[i] = import_semaphore(src.outputs_ready[i]);
                            }
                        }
                        state.pitch = pitch;
                    } catch (...) {
                        state.DropInterop();
                        state.host_interop.reset();
                        throw;
                    }
                });
    interop = std::move(shared);
#endif
}

FlyHighFrameGen::~FlyHighFrameGen() {
    // Release the presenter's reference first; Engine::host_interop keeps exported Vulkan buffers,
    // memory, and semaphores alive until DropInterop() and fh_stream/model/engine_destroy() finish
    // on the worker thread (even if teardown exceeds the 5s wait).
    interop.reset();
    if (worker) {
        worker->late = {};
        if (!worker->StopAndWait(std::chrono::seconds{5})) {
            LOG_WARNING(Render_Vulkan,
                        "FlyHigh did not finish shutting down within 5s; keeping shared interop "
                        "resources alive until the worker exits");
        }
    }
}

void FlyHighFrameGen::Reset() {
    reset_pending = true;
    late_frames = 0;
}

size_t FlyHighFrameGen::Process(Scheduler& scheduler, VkImage source, size_t generations) {
    using namespace std::chrono_literals;

    // No in-betweens while FlyHigh is late (loading, a hitch); it gives up only when that lasts.
    const auto skip = [this](std::chrono::steady_clock::time_point now) -> size_t {
        if (late_frames++ == 0) {
            late_since = now;
        }
        if (now - late_logged >= 10s) {
            late_logged = now;
            LOG_WARNING(Render_Vulkan,
                        "FlyHigh is late (over its frame budget); no generated frames until it "
                        "catches up");
        }
        if (late_frames >= LATE_LIMIT_FRAMES && now - late_since >= LATE_LIMIT) {
            Fail(fmt::format("it missed its frame budget {} frames in a row", late_frames));
        }
        return 0;
    };

    try {
        if (worker->late.valid()) {
            if (worker->late.wait_for(0s) != std::future_status::ready) {
                // Frames go by without it: the next pair would span them.
                reset_pending = true;
                return skip(std::chrono::steady_clock::now());
            }
            // Its in-betweens are of an older pair. Its copies out or drain still signaled.
            const Worker::Outcome late_outcome = worker->late.get();
            if (interop) {
                Interop::Slot& late_slot = interop->slots[late_outcome.slot_index];
                for (size_t i = 0; i < late_outcome.made; ++i) {
                    late_slot.signaled[i] = true;
                }
                if (late_outcome.drain_signaled) {
                    late_slot.signaled[0] = true;
                }
            }
        }
        const bool shared = interop != nullptr;
        const size_t slot_index = shared ? interop->cursor : 0;
        if (shared) {
            Interop::Slot& ring_slot = interop->slots[slot_index];
            // Drain any leftover binary semaphore signals (from a late or unconsumed frame) before
            // reusing this ring slot, then ensure prior Host+FlyHigh GPU work on this slot is done.
            for (size_t i = 0; i < MAX_GENERATIONS; ++i) {
                if (std::exchange(ring_slot.signaled[i], false)) {
                    ring_slot.host_read_tick =
                        (std::max)(ring_slot.host_read_tick,
                                   scheduler.Flush({}, *ring_slot.outputs_ready[i]));
                }
            }
            if (ring_slot.host_read_tick != 0 && !scheduler.IsFree(ring_slot.host_read_tick)) {
                scheduler.Wait(ring_slot.host_read_tick);
            }
        }

        const bool acquire_input = shared && interop->slots[slot_index].input_external;
        scheduler.RequestOutsideRenderPassOperationContext();
        scheduler.Record([source, staging_image = *staging,
                          buffer = shared ? *interop->slots[slot_index].buffers[0] : *readback,
                          row_length = shared ? interop->pitch / 4 : 0,
                          family = shared ? interop->family : VK_QUEUE_FAMILY_IGNORED,
                          extent = extent, shared, acquire_input](vk::CommandBuffer cmdbuf) {
            const std::array before{
                Transition(source, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                           VK_ACCESS_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                Transition(staging_image, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
            };
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                       VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT, 0, {}, {}, before);
            cmdbuf.BlitImage(source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging_image,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, WholeBlit(extent),
                             VK_FILTER_NEAREST);
            const std::array after{
                Transition(source, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL),
                Transition(staging_image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
            };
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT |
                                       VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                   0, {}, {}, after);
            if (acquire_input) {
                // Re-acquire shared input buffer from FlyHigh's device before overwriting.
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                       BufferBarrier(buffer, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                                                     VK_QUEUE_FAMILY_EXTERNAL, family));
            }
            cmdbuf.CopyImageToBuffer(staging_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer,
                                     RowsCopy(extent, row_length));
            if (shared) {
                // Released to FlyHigh's device; the semaphore signal after it carries the writes.
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0,
                                       BufferBarrier(buffer, VK_ACCESS_TRANSFER_WRITE_BIT, 0,
                                                     family, VK_QUEUE_FAMILY_EXTERNAL));
            } else {
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                       0,
                                       BufferBarrier(buffer, VK_ACCESS_TRANSFER_WRITE_BIT,
                                                     VK_ACCESS_HOST_READ_BIT,
                                                     VK_QUEUE_FAMILY_IGNORED,
                                                     VK_QUEUE_FAMILY_IGNORED));
            }
        });

        std::vector<u8> source_bytes;
        if (shared) {
            Interop::Slot& ring_slot = interop->slots[slot_index];
            ring_slot.input_external = true;
            // FlyHigh's copy in waits on a binary semaphore: the signal must be submitted first.
            const u64 input_tick = scheduler.Flush(*ring_slot.input_ready);
            scheduler.WaitWorker();
            ring_slot.host_read_tick = (std::max)(ring_slot.host_read_tick, input_tick);
            interop->active_slot = slot_index;
            interop->cursor = (slot_index + 1) % INTEROP_SLOTS;
        } else {
            scheduler.Finish();
            readback.Invalidate();
            const auto mapped = readback.Mapped().first(static_cast<size_t>(buffer_size));
            source_bytes.assign(mapped.begin(), mapped.end());
        }

        const auto budget = !generated_once && generations != 0 ? 2s : 50ms;
        const auto deadline = std::chrono::steady_clock::now() + budget;
        auto result = worker->Post(
            [shared, slot_index, reset = std::exchange(reset_pending, false),
             input = std::move(source_bytes), wanted = std::min(generations, MAX_GENERATIONS),
             bytes = static_cast<size_t>(buffer_size)](Worker::Engine& state) -> Worker::Outcome {
                const auto& fh = state.fh;
                if (reset) {
                    state.Check(fh.fh_stream_reset(state.stream), "fh_stream_reset");
                }
                const int input_slot = fh.fh_stream_next_input(state.stream, nullptr, 0);
                state.Check(input_slot, "fh_stream_next_input");
                if (shared) {
                    const auto& imported = state.slots[slot_index];
                    state.Check(fh.fh_stream_copy_in(state.stream, state.engine,
                                                     static_cast<u32>(input_slot), imported.input,
                                                     state.pitch, imported.input_ready, 0),
                                "fh_stream_copy_in");
                } else {
                    state.Check(fh.fh_stream_write_rgba(state.stream, state.engine,
                                                        static_cast<u32>(input_slot), input.data(),
                                                        input.size()),
                                "fh_stream_write_rgba");
                }
                const double pts = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - state.start).count();
                FhPush push{};
                state.Check(fh.fh_stream_push(state.stream, state.engine,
                                              static_cast<u32>(input_slot), pts, &push),
                            "fh_stream_push");

                Worker::Outcome outcome{.slot_index = slot_index};
                size_t count = push.ready ? wanted : 0;
                for (size_t i = 0; i < count; ++i) {
                    const float t = static_cast<float>(i + 1) / static_cast<float>(count + 1);
                    const int written = fh.fh_stream_generate(state.stream, state.engine, t,
                                                              static_cast<u32>(i));
                    state.Check(written, "fh_stream_generate");
                    if (written == 0) {
                        // The source frame is enough for this interval: nothing in between.
                        count = 0;
                        break;
                    }
                }
                for (size_t i = 0; i < count; ++i) {
                    const u32 out = static_cast<u32>(i);
                    if (shared) {
                        const auto& imported = state.slots[slot_index];
                        state.Check(fh.fh_stream_copy_out(state.stream, state.engine, out,
                                                          imported.outputs[i], state.pitch,
                                                          imported.outputs_ready[i], 0),
                                    "fh_stream_copy_out");
                    } else {
                        outcome.frames[i].resize(bytes);
                        const int copied = fh.fh_stream_read_rgba(state.stream, state.engine, out,
                                                                  outcome.frames[i].data(),
                                                                  outcome.frames[i].size());
                        state.Check(copied, "fh_stream_read_rgba");
                        if (static_cast<size_t>(copied) != bytes) {
                            Fail("FlyHigh returned an incomplete frame");
                        }
                    }
                    outcome.made = i + 1;
                }
                if (shared && outcome.made == 0) {
                    // Signal outputs_ready[0] once copy_in + push finish on FlyHigh's queue so the
                    // host can track slot completion without blocking the CPU even across streaks
                    // of 0-generation frames.
                    state.Check(
                        fh.fh_vk_signal(state.engine, state.slots[slot_index].outputs_ready[0], 0),
                        "fh_vk_signal");
                    outcome.drain_signaled = true;
                }
                return outcome;
            });
        if (result.wait_until(deadline) != std::future_status::ready) {
            // Its results are dropped when it ends; the next frames wait for that.
            worker->late = std::move(result);
            return skip(std::chrono::steady_clock::now());
        }
        Worker::Outcome outcome = result.get();
        late_frames = 0;
        if (shared) {
            Interop::Slot& ring_slot = interop->slots[slot_index];
            for (size_t i = 0; i < outcome.made; ++i) {
                ring_slot.signaled[i] = true;
            }
            if (outcome.drain_signaled) {
                // Non-blocking GPU wait so the slot's host_read_tick proves FlyHigh's copy_in
                // completed before this slot wraps around 3 frames later.
                ring_slot.host_read_tick =
                    (std::max)(ring_slot.host_read_tick,
                               scheduler.Flush({}, *ring_slot.outputs_ready[0]));
            }
        } else {
            for (size_t i = 0; i < outcome.made; ++i) {
                std::ranges::copy(outcome.frames[i], uploads[i].Mapped().begin());
                uploads[i].Flush();
            }
        }
        generated_once |= outcome.made != 0;
        return outcome.made;
    } catch (const std::runtime_error&) {
        // The caller drops FlyHigh next: nothing the GPU still runs may use its objects.
        scheduler.Finish();
        throw;
    }
}

VkSemaphore FlyHighFrameGen::Generate(Scheduler& scheduler, VkImage destination,
                                      size_t generation) {
    const bool shared = interop != nullptr;
    VkSemaphore wait_semaphore = VK_NULL_HANDLE;
    VkBuffer source_buffer = VK_NULL_HANDLE;
    if (shared) {
        Interop::Slot& ring_slot = interop->slots[interop->active_slot];
        source_buffer = *ring_slot.buffers[1 + generation];
        if (std::exchange(ring_slot.signaled[generation], false)) {
            wait_semaphore = *ring_slot.outputs_ready[generation];
        }
    } else {
        source_buffer = *uploads[generation];
    }
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([destination, staging_image = *staging, buffer = source_buffer,
                      row_length = shared ? interop->pitch / 4 : 0,
                      family = shared ? interop->family : VK_QUEUE_FAMILY_IGNORED,
                      extent = extent, shared](vk::CommandBuffer cmdbuf) {
        if (shared) {
            // Acquired from FlyHigh's device; the caller's Flush waits on outputs_ready at
            // VK_PIPELINE_STAGE_TRANSFER_BIT directly.
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                   BufferBarrier(buffer, 0, VK_ACCESS_TRANSFER_READ_BIT,
                                                 VK_QUEUE_FAMILY_EXTERNAL, family));
        }
        cmdbuf.PipelineBarrier(
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
            Transition(staging_image, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL));
        cmdbuf.CopyBufferToImage(buffer, staging_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 RowsCopy(extent, row_length));
        const std::array before{
            Transition(staging_image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
            Transition(destination, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT |
                                   VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                               VK_PIPELINE_STAGE_TRANSFER_BIT, 0, {}, {}, before);
        cmdbuf.BlitImage(staging_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, destination,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, WholeBlit(extent),
                         VK_FILTER_NEAREST);
        cmdbuf.PipelineBarrier(
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
            Transition(destination, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL));
    });
    return wait_semaphore;
}

void FlyHighFrameGen::NoteSubmittedTick(u64 tick) {
    if (interop) {
        Interop::Slot& ring_slot = interop->slots[interop->active_slot];
        ring_slot.host_read_tick = (std::max)(ring_slot.host_read_tick, tick);
    }
}

} // namespace Vulkan
