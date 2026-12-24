// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/logging.h"
#include "common/settings.h"
#include "video_core/fire_emblem_upscale.h"
#include "video_core/renderer_vulkan/vk_amd_frame_gen.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/vulkan_common/ffx_runtime.h"
#include "video_core/vulkan_common/vulkan_device.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "api/include/ffx_api.h"
#include "api/include/ffx_api_types.h"
#include "api/include/vk/ffx_api_vk.h"
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#endif
#include "framegeneration/include/ffx_framegeneration.h"
#include "framegeneration/include/vk/ffx_api_framegeneration_vk.h"
#ifdef __clang__
#pragma clang diagnostic pop
#endif
#endif

namespace Vulkan::AmdFrameGen {

namespace {
std::atomic<u64> generated_frames{0};
/// Presents in a row with no generated frame (menus and loading screens have no game motion).
std::atomic<u32> idle_presents{~0U};
constexpr u32 IdlePresentsToFullRate = 10;
} // Anonymous namespace

u64 GeneratedFrames() {
    return generated_frames.load(std::memory_order_relaxed);
}

bool GeneratingNow() {
    return idle_presents.load(std::memory_order_relaxed) < IdlePresentsToFullRate;
}

bool Requested() {
#ifdef _WIN32
    return Settings::values.frame_gen.GetValue() &&
           Settings::values.frame_gen_type.GetValue() == Settings::FrameGenType::AmdFsr;
#else
    return false;
#endif
}

bool MotionWanted() {
    return Requested() && SwapchainActive();
}

#ifdef _WIN32

namespace {

using Api = FfxRuntime::Api;

VkDeviceContext DeviceContext(const Device& device) {
    return VkDeviceContext{
        .vkDevice = *device.GetLogical(),
        .vkPhysicalDevice = static_cast<VkPhysicalDevice>(device.GetPhysical()),
        .vkDeviceProcAddr = device.GetDispatchLoader().vkGetDeviceProcAddr,
    };
}

struct Retired {
    ffxContext context;
    u64 present_count;
};

struct State {
    // AMD's FFX contexts are not thread-safe: Prepare runs on the scheduler worker thread,
    // Present (and AMD's frame generation callback inside it) runs on the present thread.
    std::mutex mutex;
    std::shared_ptr<const Api> runtime;
    const Api* api{};
    VkDevice device{};
    const Device* owner{};
    VkExtent2D display{};
    VkExtent2D max_render_size{};
    VkFormat format{VK_FORMAT_UNDEFINED};
    VkColorSpaceKHR color_space{VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
    bool depth_inverted{};
    bool depth_infinite{};
    bool async_workloads{};
    u32 context_retries{};
    u64 delayed_frame{};
    ffxContext swapchain_context{};
    ffxContext frame_gen_context{};
    VkSwapchainKHR swapchain{};
    ffxQueryDescSwapchainReplacementFunctionsVK functions{};
    std::vector<Retired> retired;
    u64 present_count{};
    u64 next_frame_id{1};
    u64 configured_frame_id{};
    bool generating{};
    bool prepare_failed{};
    std::string version;
    std::string unavailable_reason;
    // AMD submits to the graphics queue from its own threads; serialize with the emulator.
    VkQueue game_queue{};
    PFN_vkQueueSubmit queue_submit{};
    std::mutex* submit_mutex{};
    bool used_by_earlier_game{};
};

State& GetState() {
    static State state;
    return state;
}

std::atomic<u64> prepared_frame{0};

VkResult SubmitToGameQueue(uint32_t count, const VkSubmitInfo* submits, VkFence fence) {
    State& state = GetState();
    std::scoped_lock lock{*state.submit_mutex};
    return state.queue_submit(state.game_queue, count, submits, fence);
}

ffxReturnCode_t DispatchFrameGeneration(ffxDispatchDescFrameGeneration* params, void* user) {
    State& state = *static_cast<State*>(user);
    return state.api->dispatch(&state.frame_gen_context, &params->header);
}

void DestroyRetired(State& state, bool all) {
    std::erase_if(state.retired, [&](Retired& entry) {
        if (!all && state.present_count < entry.present_count + 16) {
            return false;
        }
        state.api->destroy_context(&entry.context, nullptr);
        return true;
    });
}

void RetireFrameGenContext(State& state) {
    if (!state.frame_gen_context) {
        return;
    }
    ffxConfigureDescFrameGeneration config{};
    config.header.type = FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION;
    config.swapChain = state.swapchain;
    config.frameGenerationEnabled = false;
    config.frameID = state.configured_frame_id;
    state.api->configure(&state.frame_gen_context, &config.header);
    state.retired.push_back({state.frame_gen_context, state.present_count});
    state.frame_gen_context = nullptr;
    state.generating = false;
}

/// Returns true when FSR 3.1 frame generation should be selected instead of FSR 4.
/// FSR 4 frame generation requires FP8 shader math (Radeon RX 9000 / RDNA 4); on all other GPUs
/// (RDNA 2/3, NVIDIA, Intel) Auto selects FSR 3.1. EDEN_NX2_AMD_FG_VERSION=3.1 forces FSR 3.1.
bool WantFsr31(const Device& device) {
    static const int env_override = [] {
        const char* const value = std::getenv("EDEN_NX2_AMD_FG_VERSION");
        if (!value || value[0] == '\0') {
            return 0;
        }
        if (value[0] == '3') {
            return 3;
        }
        if (value[0] == '4') {
            return 4;
        }
        return 0;
    }();
    if (env_override == 3) {
        return true;
    }
    if (env_override == 4) {
        return false;
    }
    if (Settings::values.frame_gen_amd_version.GetValue() == Settings::AmdFrameGenVersion::Fsr31) {
        return true;
    }
    const bool fsr4_capable = device.IsFloat8Supported();
    static std::once_flag logged;
    std::call_once(logged, [&] {
        LOG_INFO(Render_Vulkan, "AMD FSR frame generation: Auto selects FSR {} on {} ({})",
                 fsr4_capable ? "4" : "3.1", device.GetModelName(),
                 fsr4_capable ? "FP8 supported" : "no FP8 shader math");
    });
    return !fsr4_capable;
}

std::optional<std::pair<u64, std::string>> NewestFsr3(const Api& api, VkDeviceContext& vk_context,
                                                      u64 create_type) {
    u64 count = 0;
    ffxQueryDescGetVersions versions{};
    versions.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
    versions.createDescType = create_type;
    versions.device = &vk_context;
    versions.outputCount = &count;
    if (api.query(nullptr, &versions.header) != FFX_API_RETURN_OK || count == 0) {
        return std::nullopt;
    }
    std::vector<u64> ids(count);
    std::vector<const char*> names(count);
    versions.versionIds = ids.data();
    versions.versionNames = names.data();
    if (api.query(nullptr, &versions.header) != FFX_API_RETURN_OK) {
        return std::nullopt;
    }
    for (u64 i = 0; i < count; ++i) {
        const std::string name = names[i] ? names[i] : "";
        if (name.starts_with("3.")) {
            return std::pair{ids[i], name};
        }
    }
    return std::nullopt;
}

bool CreateFrameGenContext(State& state, const Device& device, VkExtent2D display,
                           VkExtent2D max_render, VkFormat format, VkColorSpaceKHR color_space,
                           bool depth_inverted, bool depth_infinite) {
    VkDeviceContext vk_context = DeviceContext(device);
    ffxCreateBackendVKDesc backend{};
    backend.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK;
    backend.deviceContext = vk_context;
    ffxCreateContextDescFrameGenerationVersion version{};
    version.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION_VERSION;
    version.version = FFX_FRAMEGENERATION_VERSION;

    const bool async_workloads = Settings::values.frame_gen_amd_async.GetValue();
    u32 flags = 0;
    if (async_workloads) {
        flags |= FFX_FRAMEGENERATION_ENABLE_ASYNC_WORKLOAD_SUPPORT;
    }
    if (depth_inverted) {
        flags |= FFX_FRAMEGENERATION_ENABLE_DEPTH_INVERTED;
    }
    if (depth_infinite) {
        flags |= FFX_FRAMEGENERATION_ENABLE_DEPTH_INFINITE;
    }
    if (color_space == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT) {
        flags |= FFX_FRAMEGENERATION_ENABLE_HIGH_DYNAMIC_RANGE;
    }

    ffxCreateContextDescFrameGeneration create{};
    create.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION;
    create.flags = flags;
    create.displaySize = {display.width, display.height};
    create.maxRenderSize = {(std::max)(display.width, max_render.width),
                            (std::max)(display.height, max_render.height)};
    create.backBufferFormat = ffxApiGetSurfaceFormatVK(format);
    create.header.pNext = &version.header;
    version.header.pNext = &backend.header;

    const auto try_create = [&](bool force_fsr31) -> ffxReturnCode_t {
        ffxOverrideVersion override_version{};
        override_version.header.type = FFX_API_DESC_TYPE_OVERRIDE_VERSION;
        version.header.pNext = &backend.header;
        if (force_fsr31) {
            if (const auto fsr3 = NewestFsr3(*state.api, vk_context,
                                             FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION)) {
                override_version.versionId = fsr3->first;
                override_version.header.pNext = &backend.header;
                version.header.pNext = &override_version.header;
                LOG_INFO(Render_Vulkan, "AMD FSR frame generation: requesting FSR {}",
                         fsr3->second);
            }
        }
        return state.api->create_context(&state.frame_gen_context, &create.header, nullptr);
    };

    const bool want_fsr31 = WantFsr31(device);
    ffxReturnCode_t result = try_create(want_fsr31);
    if (result != FFX_API_RETURN_OK && !want_fsr31) {
        LOG_WARNING(Render_Vulkan,
                    "AMD FSR frame generation: FSR 4 context creation failed ({}), retrying with "
                    "FSR 3.1",
                    result);
        state.frame_gen_context = nullptr;
        result = try_create(true);
    }
    if (result != FFX_API_RETURN_OK) {
        LOG_ERROR(Render_Vulkan, "AMD FSR frame generation: context creation failed ({})", result);
        state.frame_gen_context = nullptr;
        return false;
    }

    ffxQueryGetProviderVersion provider{};
    provider.header.type = FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION;
    state.api->query(&state.frame_gen_context, &provider.header);
    state.version = provider.versionName ? provider.versionName : "unknown";
    state.max_render_size = {create.maxRenderSize.width, create.maxRenderSize.height};
    state.depth_inverted = depth_inverted;
    state.depth_infinite = depth_infinite;
    state.async_workloads = async_workloads;
    LOG_INFO(Render_Vulkan,
             "AMD FSR frame generation {} ready at {}x{} (maxRender {}x{}, depth_inverted={}, "
             "depth_infinite={}, async={}) on {}",
             state.version, display.width, display.height, create.maxRenderSize.width,
             create.maxRenderSize.height, depth_inverted, depth_infinite, async_workloads,
             device.GetModelName());
    return true;
}

FfxApiResource ImageResource(const PrepareImage& image, u32 usage) {
    FfxApiResourceDescription description{};
    description.type = FFX_API_RESOURCE_TYPE_TEXTURE2D;
    description.format = ffxApiGetSurfaceFormatVK(image.format);
    description.width = image.extent.width;
    description.height = image.extent.height;
    description.depth = 1;
    description.mipCount = 1;
    description.flags = FFX_API_RESOURCE_FLAGS_NONE;
    description.usage = usage;
    return ffxApiGetResourceVK(reinterpret_cast<void*>(image.image), description,
                               FFX_API_RESOURCE_STATE_COMPUTE_READ);
}

VkImageMemoryBarrier Barrier(const PrepareImage& image, VkAccessFlags src, VkAccessFlags dst,
                             VkImageLayout old_layout, VkImageLayout new_layout) {
    return VkImageMemoryBarrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = src,
        .dstAccessMask = dst,
        .oldLayout = old_layout,
        .newLayout = new_layout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image.image,
        .subresourceRange{
            .aspectMask = image.barrier_aspect,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
    };
}

void ResetFrames(State& state) {
    prepared_frame.store(0);
    state.next_frame_id = 1;
    state.configured_frame_id = 0;
    state.delayed_frame = 0;
    state.generating = false;
    state.prepare_failed = false;
    state.context_retries = 0;
    state.present_count = 0;
    idle_presents.store(~0U, std::memory_order_relaxed);
}

} // Anonymous namespace

std::string ActiveVersion() {
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    return state.version;
}

std::string UnavailableReason() {
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    return state.unavailable_reason;
}

VkSwapchainKHR CreateSwapchain(const Device& device, std::mutex& submit_mutex,
                               const VkSwapchainCreateInfoKHR& create_info) {
    if (!Requested()) {
        return VK_NULL_HANDLE;
    }
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    state.unavailable_reason.clear();

    if (!device.GetFrameGenPresentQueue()) {
        state.unavailable_reason = "no spare Vulkan present queue available on this GPU";
        return VK_NULL_HANDLE;
    }
    if (state.used_by_earlier_game) {
        state.unavailable_reason = "restart Lichii to re-enable AMD FSR frame generation after "
                                   "stopping a game";
        static bool logged = false;
        if (!std::exchange(logged, true)) {
            LOG_WARNING(Render_Vulkan, "AMD FSR frame generation: {}", state.unavailable_reason);
        }
        return VK_NULL_HANDLE;
    }
    if (!state.runtime) {
        state.runtime = FfxRuntime::AcquireFrameGen();
    }
    state.api = state.runtime.get();
    if (!state.api) {
        state.unavailable_reason =
            "missing amd_fidelityfx_loader_vk.dll or amd_fidelityfx_framegeneration_vk.dll in "
            "user/fidelityfx";
        return VK_NULL_HANDLE;
    }

    state.device = *device.GetLogical();
    state.game_queue = *device.GetGraphicsQueue();
    state.queue_submit = device.GetDispatchLoader().vkQueueSubmit;
    state.submit_mutex = &submit_mutex;
    const VkQueueInfoFFXAPI game{state.game_queue, device.GetGraphicsFamily(), SubmitToGameQueue};

    ffxCreateContextDescFrameGenerationSwapChainVersionVK version{};
    version.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_VERSION_VK;
    version.version = FFX_FRAMEGENERATION_SWAPCHAIN_VK_VERSION;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    ffxCreateContextDescFrameGenerationSwapChainVK desc{};
    desc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FGSWAPCHAIN_VK;
    desc.header.pNext = &version.header;
    desc.physicalDevice = static_cast<VkPhysicalDevice>(device.GetPhysical());
    desc.device = state.device;
    desc.swapchain = &swapchain;
    desc.allocator = nullptr;
    desc.createInfo = create_info;
    desc.createInfo.oldSwapchain = VK_NULL_HANDLE;

    const u32 frame_gen_family = device.GetFrameGenPresentFamily();
    const u32 async_compute_family = device.GetFrameGenAsyncComputeFamily();
    const std::array<u32, 2> fg_queue_families{device.GetGraphicsFamily(), frame_gen_family};
    if (frame_gen_family != device.GetGraphicsFamily()) {
        desc.createInfo.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
        desc.createInfo.queueFamilyIndexCount = static_cast<u32>(fg_queue_families.size());
        desc.createInfo.pQueueFamilyIndices = fg_queue_families.data();
    }
    const VkQueue present_q = device.GetFrameGenPresentQueue();
    const VkQueue acquire_q = device.GetFrameGenAcquireQueue();
    const VkQueue async_q = device.GetFrameGenAsyncComputeQueue();
    desc.gameQueue = game;
    desc.presentQueue = present_q ? VkQueueInfoFFXAPI{present_q, frame_gen_family, nullptr} : game;
    desc.asyncComputeQueue =
        async_q ? VkQueueInfoFFXAPI{async_q, async_compute_family, nullptr} : game;
    desc.imageAcquireQueue =
        acquire_q ? VkQueueInfoFFXAPI{acquire_q, frame_gen_family, nullptr} : game;

    static const ffxApiMessage log_message = [](uint32_t type, const wchar_t* message) {
        static std::atomic<u32> count{};
        const u32 n = count.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n > 64 && n % 500 != 0) {
            return;
        }
        const int size = WideCharToMultiByte(CP_UTF8, 0, message, -1, nullptr, 0, nullptr, nullptr);
        std::string text(size > 0 ? size - 1 : 0, '\0');
        if (size > 1) {
            WideCharToMultiByte(CP_UTF8, 0, message, -1, text.data(), size, nullptr, nullptr);
        }
        if (type == FFX_API_MESSAGE_TYPE_ERROR) {
            LOG_ERROR(Render_Vulkan, "AMD FidelityFX FG: {}", text);
        } else {
            LOG_WARNING(Render_Vulkan, "AMD FidelityFX FG: {}", text);
        }
    };
    for (const u64 effect : {u64{FFX_API_EFFECT_ID_FRAMEGENERATIONSWAPCHAIN_VK},
                             u64{FFX_API_EFFECT_ID_FRAMEGENERATION}}) {
        ffxConfigureDescGlobalDebug debug{};
        debug.header.type = FFX_API_CONFIGURE_DESC_TYPE_GLOBALDEBUG;
        debug.effectId = effect;
        debug.fpMessage = log_message;
        debug.debugLevel = FFX_API_CONFIGURE_GLOBALDEBUG_LEVEL_WARNINGS |
                           FFX_API_CONFIGURE_GLOBALDEBUG_LEVEL_ERRORS;
        state.api->configure(nullptr, &debug.header);
    }

    const auto& ci = desc.createInfo;
    LOG_INFO(Render_Vulkan,
             "AMD FSR frame generation: creating swapchain {}x{} format {} colour space {} "
             "present mode {} images {}; game family {}, fg present family {}",
             ci.imageExtent.width, ci.imageExtent.height, static_cast<int>(ci.imageFormat),
             static_cast<int>(ci.imageColorSpace), static_cast<int>(ci.presentMode),
             ci.minImageCount, device.GetGraphicsFamily(), frame_gen_family);

    VkDeviceContext vk_context = DeviceContext(device);
    std::vector<std::pair<u64, std::string>> offered;
    {
        u64 count = 0;
        ffxQueryDescGetVersions versions{};
        versions.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
        versions.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_FGSWAPCHAIN_VK;
        versions.device = &vk_context;
        versions.outputCount = &count;
        if (state.api->query(nullptr, &versions.header) == FFX_API_RETURN_OK && count > 0) {
            std::vector<u64> ids(count);
            std::vector<const char*> names(count);
            versions.versionIds = ids.data();
            versions.versionNames = names.data();
            if (state.api->query(nullptr, &versions.header) == FFX_API_RETURN_OK) {
                for (u64 i = 0; i < count; ++i) {
                    offered.emplace_back(ids[i], names[i] ? names[i] : "?");
                }
            }
        }
        std::string list;
        for (const auto& [id, name] : offered) {
            list += (list.empty() ? "" : ", ") + name;
        }
        LOG_INFO(Render_Vulkan, "AMD FSR frame generation: swapchain versions offered: {}",
                 list.empty() ? "none" : list);
    }

    std::vector<std::optional<std::pair<u64, std::string>>> attempts{std::nullopt};
    for (const auto& entry : offered) {
        attempts.emplace_back(entry);
    }
    if (WantFsr31(device)) {
        std::vector<std::optional<std::pair<u64, std::string>>> fsr3;
        for (const auto& entry : offered) {
            if (entry.second.starts_with("3.")) {
                fsr3.emplace_back(entry);
            }
        }
        if (!fsr3.empty()) {
            attempts = std::move(fsr3);
        }
    }

    ffxReturnCode_t result = FFX_API_RETURN_ERROR;
    for (const auto& attempt : attempts) {
        ffxOverrideVersion override_version{};
        override_version.header.type = FFX_API_DESC_TYPE_OVERRIDE_VERSION;
        version.header.pNext = nullptr;
        if (attempt) {
            override_version.versionId = attempt->first;
            version.header.pNext = &override_version.header;
        }
        swapchain = VK_NULL_HANDLE;
        state.swapchain_context = nullptr;
        result = state.api->create_context(&state.swapchain_context, &desc.header, nullptr);
        const std::string name = attempt ? attempt->second : std::string{"default"};
        if (result == FFX_API_RETURN_OK && swapchain != VK_NULL_HANDLE) {
            state.functions = {};
            state.functions.header.type = FFX_API_QUERY_DESC_TYPE_FGSWAPCHAIN_FUNCTIONS_VK;
            const ffxReturnCode_t query =
                state.api->query(&state.swapchain_context, &state.functions.header);
            if (query == FFX_API_RETURN_OK && state.functions.pOutQueuePresentKHR &&
                state.functions.pOutAcquireNextImageKHR &&
                state.functions.pOutGetSwapchainImagesKHR) {
                LOG_INFO(Render_Vulkan, "AMD FSR frame generation: swapchain {} started", name);
                break;
            }
            LOG_WARNING(Render_Vulkan,
                        "AMD FSR frame generation: swapchain {} returned incomplete functions ({})",
                        name, query);
            result = FFX_API_RETURN_ERROR;
        } else {
            LOG_WARNING(Render_Vulkan, "AMD FSR frame generation: swapchain {} failed ({})", name,
                        result);
        }
        if (state.swapchain_context) {
            state.api->destroy_context(&state.swapchain_context, nullptr);
        }
        state.swapchain_context = nullptr;
        swapchain = VK_NULL_HANDLE;
    }

    if (result != FFX_API_RETURN_OK || swapchain == VK_NULL_HANDLE) {
        state.unavailable_reason =
            fmt::format("FidelityFX swapchain creation failed (error {})", result);
        LOG_ERROR(Render_Vulkan, "AMD FSR frame generation: {}; falling back to normal swapchain",
                  state.unavailable_reason);
        state.swapchain_context = nullptr;
        return VK_NULL_HANDLE;
    }

    state.swapchain = swapchain;
    state.owner = &device;
    ResetFrames(state);
    state.display = create_info.imageExtent;
    state.format = create_info.imageFormat;
    state.color_space = create_info.imageColorSpace;

    const bool duskbloods =
        Settings::GetCurrentProgramID() == VideoCommon::FireEmblemUpscale::DuskbloodsProgramId;
    const VkExtent2D initial_max_render{3840u, 2160u};
    if (!CreateFrameGenContext(state, device, create_info.imageExtent, initial_max_render,
                               create_info.imageFormat, create_info.imageColorSpace, duskbloods,
                               duskbloods)) {
        LOG_WARNING(Render_Vulkan,
                    "AMD FSR frame generation: swapchain active, presenting without generation");
    }
    return swapchain;
}

void WaitForPresents() {
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    if (!state.swapchain_context || !state.api) {
        return;
    }
    ffxDispatchDescFrameGenerationSwapChainWaitForPresentsVK wait{};
    wait.header.type = FFX_API_DISPATCH_DESC_TYPE_FGSWAPCHAIN_WAIT_FOR_PRESENTS_VK;
    state.api->dispatch(&state.swapchain_context, &wait.header);
}

void DestroySwapchain(const Device& device, VkSwapchainKHR swapchain) {
    WaitForPresents();
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    RetireFrameGenContext(state);
    DestroyRetired(state, true);
    if (state.swapchain_context && state.api) {
        state.api->destroy_context(&state.swapchain_context, nullptr);
        state.swapchain_context = nullptr;
    }
    if (swapchain && state.functions.pOutDestroySwapchainFFXAPI) {
        state.functions.pOutDestroySwapchainFFXAPI(*device.GetLogical(), swapchain, nullptr,
                                                   nullptr);
    }
    state.swapchain = VK_NULL_HANDLE;
    state.functions = {};
}

void Shutdown() {
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    if (!state.api) {
        return;
    }
    RetireFrameGenContext(state);
    DestroyRetired(state, true);
    ResetFrames(state);
    state.owner = nullptr;
    state.api = nullptr;
    state.runtime.reset();
    state.used_by_earlier_game = FfxRuntime::FrameGenerationLoaded();
    state.device = VK_NULL_HANDLE;
    state.swapchain = VK_NULL_HANDLE;
    state.version.clear();
}

std::vector<VkImage> GetImages(const Device& device, VkSwapchainKHR swapchain) {
    State& state = GetState();
    u32 count = 0;
    vk::Check(state.functions.pOutGetSwapchainImagesKHR(*device.GetLogical(), swapchain, &count,
                                                        nullptr));
    std::vector<VkImage> images(count);
    vk::Check(state.functions.pOutGetSwapchainImagesKHR(*device.GetLogical(), swapchain, &count,
                                                        images.data()));
    images.resize(count);
    return images;
}

VkResult AcquireNextImage(const Device& device, VkSwapchainKHR swapchain, VkSemaphore semaphore,
                          u32* image_index) {
    State& state = GetState();
    return state.functions.pOutAcquireNextImageKHR(*device.GetLogical(), swapchain,
                                                   (std::numeric_limits<u64>::max)(), semaphore,
                                                   VK_NULL_HANDLE, image_index);
}

void SetHdrMetadata(const Device& device, VkSwapchainKHR swapchain,
                    const VkHdrMetadataEXT& metadata) {
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    if (state.functions.pOutSetHdrMetadataEXT && swapchain) {
        state.functions.pOutSetHdrMetadataEXT(*device.GetLogical(), 1, &swapchain, &metadata);
    }
}

VkResult Present(VkQueue queue, const VkPresentInfoKHR& info, const PresentTarget& target) {
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    ++state.present_count;
    DestroyRetired(state, false);

    if (!state.frame_gen_context && state.swapchain && state.owner && !state.prepare_failed &&
        state.context_retries < 5 && state.present_count % 60 == 0) {
        ++state.context_retries;
        DestroyRetired(state, false);
        if (CreateFrameGenContext(state, *state.owner, state.display, state.max_render_size,
                                  state.format, state.color_space, state.depth_inverted,
                                  state.depth_infinite)) {
            LOG_INFO(Render_Vulkan, "AMD FSR frame generation: recovered after retry");
        }
    }

    if (state.frame_gen_context) {
        const bool generate = target.frame_id != 0;
        ffxConfigureDescFrameGeneration config{};
        config.header.type = FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION;
        config.swapChain = state.swapchain;
        config.presentCallback = nullptr;
        config.presentCallbackUserContext = nullptr;
        config.frameGenerationCallback = DispatchFrameGeneration;
        config.frameGenerationCallbackUserContext = &state;
        config.frameGenerationEnabled = generate;
        config.allowAsyncWorkloads = state.async_workloads;
        config.HUDLessColor = {};
        // EDEN_NX2_AMD_FG_DEBUG=1/2 overrides the UI debug overlay setting.
        static const char env_debug = [] {
            const char* const value = std::getenv("EDEN_NX2_AMD_FG_DEBUG");
            return value ? value[0] : '\0';
        }();
        const Settings::AmdFrameGenDebug ui_debug =
            Settings::values.frame_gen_amd_debug.GetValue();
        config.flags = (env_debug == '1' || (env_debug == '\0' &&
                                             ui_debug == Settings::AmdFrameGenDebug::TearLines))
                           ? FFX_FRAMEGENERATION_FLAG_DRAW_DEBUG_TEAR_LINES
                       : (env_debug == '2' || (env_debug == '\0' &&
                                               ui_debug == Settings::AmdFrameGenDebug::DebugView))
                           ? FFX_FRAMEGENERATION_FLAG_DRAW_DEBUG_VIEW
                           : 0u;
        config.onlyPresentGenerated = false;
        const VkRect2D clamped_rect = [&] {
            if (target.rect.extent.width == 0 || target.rect.extent.height == 0) {
                return VkRect2D{{0, 0}, state.display};
            }
            const s32 left = std::clamp<s32>(target.rect.offset.x, 0,
                                             static_cast<s32>(state.display.width));
            const s32 top = std::clamp<s32>(target.rect.offset.y, 0,
                                            static_cast<s32>(state.display.height));
            const u32 max_w = state.display.width - static_cast<u32>(left);
            const u32 max_h = state.display.height - static_cast<u32>(top);
            return VkRect2D{
                .offset = {left, top},
                .extent = {(std::min)(target.rect.extent.width, max_w),
                           (std::min)(target.rect.extent.height, max_h)},
            };
        }();
        config.generationRect = {clamped_rect.offset.x, clamped_rect.offset.y,
                                 static_cast<int32_t>(clamped_rect.extent.width),
                                 static_cast<int32_t>(clamped_rect.extent.height)};
        config.frameID = generate ? target.frame_id : state.configured_frame_id;

        const ffxReturnCode_t result =
            state.api->configure(&state.frame_gen_context, &config.header);
        if (result != FFX_API_RETURN_OK) {
            LOG_ERROR(Render_Vulkan,
                      "AMD FSR frame generation: configure failed ({}), disabling generation",
                      result);
            RetireFrameGenContext(state);
        } else {
            state.configured_frame_id = config.frameID;
            if (generate) {
                generated_frames.fetch_add(1, std::memory_order_relaxed);
                idle_presents.store(0, std::memory_order_relaxed);
            } else if (const u32 idle = idle_presents.load(std::memory_order_relaxed);
                       idle < IdlePresentsToFullRate) {
                idle_presents.store(idle + 1, std::memory_order_relaxed);
            }
            if (generate != state.generating) {
                state.generating = generate;
                LOG_INFO(Render_Vulkan, "AMD FSR frame generation: {} (FSR FG {})",
                         generate ? "generating frames" : "paused (no game motion vectors)",
                         state.version);
            }
        }
    }
    return state.functions.pOutQueuePresentKHR(queue, &info);
}

void Prepare(Scheduler& scheduler, const PrepareInputs& in) {
    if (!Requested()) {
        return;
    }
    if (in.render_size.width == 0 || in.render_size.height == 0 || in.depth.image == VK_NULL_HANDLE ||
        in.motion_vectors.image == VK_NULL_HANDLE) {
        return;
    }
    if (ffxApiGetSurfaceFormatVK(in.depth.format) == FFX_API_SURFACE_FORMAT_UNKNOWN ||
        ffxApiGetSurfaceFormatVK(in.motion_vectors.format) == FFX_API_SURFACE_FORMAT_UNKNOWN) {
        return;
    }
    {
        State& state = GetState();
        std::scoped_lock lock{state.mutex};
        if (!state.swapchain || state.prepare_failed) {
            return;
        }
    }
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([in](vk::CommandBuffer cmdbuf) {
        State& state = GetState();
        std::scoped_lock lock{state.mutex};
        if (!state.swapchain || !state.owner || state.prepare_failed) {
            return;
        }
        // Recreate the FG context if depth polarity/infinity or max render size changed.
        const bool need_recreate =
            !state.frame_gen_context || state.depth_inverted != in.depth_inverted ||
            state.depth_infinite != in.depth_infinite ||
            in.render_size.width > state.max_render_size.width ||
            in.render_size.height > state.max_render_size.height;
        if (need_recreate) {
            RetireFrameGenContext(state);
            const VkExtent2D new_max{
                (std::max)(state.max_render_size.width, in.render_size.width),
                (std::max)(state.max_render_size.height, in.render_size.height),
            };
            if (!CreateFrameGenContext(state, *state.owner, state.display, new_max, state.format,
                                       state.color_space, in.depth_inverted, in.depth_infinite)) {
                state.prepare_failed = true;
                return;
            }
        }

        constexpr VkAccessFlags WRITES =
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        const std::array to_read{
            Barrier(in.depth, WRITES, VK_ACCESS_SHADER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
            Barrier(in.motion_vectors, WRITES, VK_ACCESS_SHADER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, {}, {}, to_read);

        const u64 frame_id = state.next_frame_id++;
        ffxDispatchDescFrameGenerationPrepareV2 prepare{};
        prepare.header.type = FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION_PREPARE_V2;
        prepare.frameID = frame_id;
        prepare.flags = 0;
        prepare.commandList = reinterpret_cast<void*>(*cmdbuf);
        prepare.renderSize = {in.render_size.width, in.render_size.height};
        prepare.jitterOffset = {in.jitter[0], in.jitter[1]};
        prepare.motionVectorScale = {in.motion_vector_scale[0], in.motion_vector_scale[1]};
        prepare.frameTimeDelta = std::clamp(in.frame_time_ms, 1.0f, 250.0f);
        prepare.reset = in.reset || need_recreate;
        prepare.cameraNear = in.camera_near;
        prepare.cameraFar = in.camera_far;
        prepare.cameraFovAngleVertical = in.camera_fov;
        prepare.viewSpaceToMetersFactor = 1.0f;
        prepare.depth = ImageResource(
            in.depth, FFX_API_RESOURCE_USAGE_READ_ONLY |
                          ((in.depth.aspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0
                               ? FFX_API_RESOURCE_USAGE_DEPTHTARGET
                               : 0u));
        prepare.motionVectors =
            ImageResource(in.motion_vectors, FFX_API_RESOURCE_USAGE_READ_ONLY);
        std::copy(in.camera_position.begin(), in.camera_position.end(), prepare.cameraPosition);
        std::copy(in.camera_up.begin(), in.camera_up.end(), prepare.cameraUp);
        std::copy(in.camera_right.begin(), in.camera_right.end(), prepare.cameraRight);
        std::copy(in.camera_forward.begin(), in.camera_forward.end(), prepare.cameraForward);

        const ffxReturnCode_t result =
            state.api->dispatch(&state.frame_gen_context, &prepare.header);

        const std::array to_general{
            Barrier(in.depth, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | WRITES,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL),
            Barrier(in.motion_vectors, VK_ACCESS_SHADER_READ_BIT,
                    VK_ACCESS_SHADER_READ_BIT | WRITES, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_IMAGE_LAYOUT_GENERAL),
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, {}, {}, to_general);

        if (result != FFX_API_RETURN_OK) {
            state.prepare_failed = true;
            LOG_ERROR(Render_Vulkan,
                      "AMD FSR frame generation: prepare failed ({}), disabling generation",
                      result);
            return;
        }
        static bool logged = false;
        if (!std::exchange(logged, true)) {
            LOG_INFO(Render_Vulkan,
                     "AMD FSR frame generation: preparing {}x{} (depth fmt {}, mv fmt {}, "
                     "mv_scale=({:.1f},{:.1f}), reversed_z={})",
                     in.render_size.width, in.render_size.height,
                     static_cast<u32>(in.depth.format), static_cast<u32>(in.motion_vectors.format),
                     in.motion_vector_scale[0], in.motion_vector_scale[1], in.depth_inverted);
        }
        prepared_frame.store(frame_id);
    });
}

bool SwapchainActive() {
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    return state.swapchain != VK_NULL_HANDLE;
}

u64 TakePreparedFrame() {
    const u64 latest = prepared_frame.exchange(0);
    // EDEN_NX2_AMD_FG_LAG=1 pairs each present with the frame prepared one present earlier.
    static const bool lag = [] {
        const char* const value = std::getenv("EDEN_NX2_AMD_FG_LAG");
        return value && value[0] == '1';
    }();
    if (!lag) {
        return latest;
    }
    return std::exchange(GetState().delayed_frame, latest);
}

#else // _WIN32

std::string ActiveVersion() {
    return {};
}
std::string UnavailableReason() {
    return "AMD FSR frame generation requires Windows";
}
VkSwapchainKHR CreateSwapchain(const Device&, std::mutex&, const VkSwapchainCreateInfoKHR&) {
    return VK_NULL_HANDLE;
}
void DestroySwapchain(const Device&, VkSwapchainKHR) {}
void WaitForPresents() {}
void Shutdown() {}
std::vector<VkImage> GetImages(const Device&, VkSwapchainKHR) {
    return {};
}
VkResult AcquireNextImage(const Device&, VkSwapchainKHR, VkSemaphore, u32*) {
    return VK_ERROR_FEATURE_NOT_PRESENT;
}
void SetHdrMetadata(const Device&, VkSwapchainKHR, const VkHdrMetadataEXT&) {}
VkResult Present(VkQueue, const VkPresentInfoKHR&, const PresentTarget&) {
    return VK_ERROR_FEATURE_NOT_PRESENT;
}
void Prepare(Scheduler&, const PrepareInputs&) {}
u64 TakePreparedFrame() {
    return 0;
}
bool SwapchainActive() {
    return false;
}

#endif // _WIN32

} // namespace Vulkan::AmdFrameGen
