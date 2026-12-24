// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <fmt/ranges.h>

#include "common/display_hdr.h"
#include "common/logging.h"
#include <ranges>
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/core_timing.h"
#include "core/frontend/graphics_context.h"
#include "video_core/capture.h"
#include "video_core/framebuffer_config.h"
#include "video_core/gpu.h"
#include "video_core/gpu_split.h"
#include "video_core/nx2_profile.h"
#include "video_core/present.h"
#include "video_core/render_trace.h"
#include "video_core/renderer_vulkan/present/util.h"
#ifdef HAS_RESHADE
#include "video_core/post_processing/fx_chain.h"
#endif
#include "video_core/renderer_vulkan/renderer_vulkan.h"
#include "video_core/renderer_vulkan/vk_blit_screen.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"
#include "video_core/renderer_vulkan/vk_swapchain.h"
#include "video_core/textures/decoders.h"
#include "video_core/vulkan_common/vk_enum_string_helper.h"
#include "video_core/vulkan_common/vulkan_address_map.h"
#include "video_core/vulkan_common/vulkan_debug_callback.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_instance.h"
#include "video_core/vulkan_common/vulkan_library.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_surface.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#ifdef EGLANTINE_STREAMLINE
#include "video_core/renderer_vulkan/vk_streamline_dlss.h"
#include "video_core/vulkan_common/streamline.h"
#include "video_core/vulkan_common/streamline_frame_gen.h"
#endif
#ifdef __ANDROID__
#include <jni.h>
#endif
namespace Vulkan {
namespace {

#ifdef HAS_LSFG
[[nodiscard]] VkExtent2D GuestExtent(std::span<const Tegra::FramebufferConfig> framebuffers) {
    if (framebuffers.empty()) {
        return VkExtent2D{};
    }

    const auto& framebuffer = framebuffers.front();
    if (framebuffer.crop_rect.IsEmpty()) {
        return VkExtent2D{.width = framebuffer.width, .height = framebuffer.height};
    }
    return VkExtent2D{
        .width = static_cast<u32>(framebuffer.crop_rect.GetWidth()),
        .height = static_cast<u32>(framebuffer.crop_rect.GetHeight()),
    };
}
#endif

constexpr VkExtent3D CaptureImageExtent{
    .width = VideoCore::Capture::LinearWidth,
    .height = VideoCore::Capture::LinearHeight,
    .depth = VideoCore::Capture::LinearDepth,
};

constexpr VkFormat CaptureFormat = VK_FORMAT_A8B8G8R8_UNORM_PACK32;

std::string GetReadableVersion(u32 version) {
    return fmt::format("{}.{}.{}", VK_VERSION_MAJOR(version), VK_VERSION_MINOR(version),
                       VK_VERSION_PATCH(version));
}

std::string GetDriverVersion(const Device& device) {
    // Extracted from
    // https://github.com/SaschaWillems/vulkan.gpuinfo.org/blob/5dddea46ea1120b0df14eef8f15ff8e318e35462/functions.php#L308-L314
    const u32 version = device.GetDriverVersion();

    if (device.GetDriverID() == VK_DRIVER_ID_NVIDIA_PROPRIETARY) {
        const u32 major = (version >> 22) & 0x3ff;
        const u32 minor = (version >> 14) & 0x0ff;
        const u32 secondary = (version >> 6) & 0x0ff;
        const u32 tertiary = version & 0x003f;
        return fmt::format("{}.{}.{}.{}", major, minor, secondary, tertiary);
    }
    if (device.GetDriverID() == VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS) {
        const u32 major = version >> 14;
        const u32 minor = version & 0x3fff;
        return fmt::format("{}.{}", major, minor);
    }
    return GetReadableVersion(version);
}

std::string BuildCommaSeparatedExtensions(
    const std::set<std::string, std::less<>>& available_extensions) {
    return fmt::format("{}", fmt::join(available_extensions, ","));
}

// The swapchain format and colour space to present in: an HDR pair the surface lists while HDR
// output is on (Off/On/Auto with the monitor's state), else SDR.
VkSurfaceFormatKHR ChooseOutputFormat(const vk::PhysicalDevice& physical, VkSurfaceKHR surface,
                                      void* window) {
    auto& monitor = Common::DisplayHdrMonitor::Instance();
    monitor.Watch(window);
    const auto output = Common::ResolveHdrOutput(
        monitor.Current(), Settings::values.hdr_mode.GetValue(),
        Settings::values.hdr_peak_luminance.GetValue(),
        Settings::values.hdr_reference_white.GetValue());
    if (output.enabled) {
        const auto formats = physical.GetSurfaceFormatsKHR(surface);
        const auto hdr =
            ChooseHdrSurfaceFormat(formats, Settings::values.hdr_swapchain.GetValue());
        if (hdr) {
            return *hdr;
        }
        LOG_WARNING(Render_Vulkan,
                    "HDR output is on, but the surface lists no HDR10 or scRGB format");
    }
#ifdef __ANDROID__
    return {VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
#else
    return {VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
#endif
}

#ifdef HAS_LSFG
/// [LICHII-DUSK] Frame generation shows its frames only while the real frame rate is at least
/// EDEN_NX2_FG_MIN_FPS (default 30; 0 always): below it generated frames carry large interpolation
/// errors and add latency. Uses a 12-frame EMA and dwell hysteresis (1.0 s pause / 1.5 s resume,
/// +5 FPS) so loading screens pause cleanly while mid-match dips never flap or trap FG off.
bool FrameGenGateOpen(f32 interval_s) {
    using Clock = std::chrono::steady_clock;
    constexpr f32 GATE_SMOOTHING = 0.08f;
    constexpr f32 HYSTERESIS_FPS = 5.0f;
    constexpr Clock::duration PAUSE_AFTER = std::chrono::milliseconds(1000);
    constexpr Clock::duration RESUME_AFTER = std::chrono::milliseconds(1500);
    static const f32 min_fps = [] {
        const char* const value = std::getenv("EDEN_NX2_FG_MIN_FPS");
        return value ? static_cast<f32>(std::strtod(value, nullptr)) : 30.0f;
    }();
    static bool open = true;
    static f32 gate_interval = 0.0f;
    static std::optional<Clock::time_point> crossed_since;
    if (min_fps <= 0.0f) {
        return open = true;
    }
    if (interval_s <= 0.0f) {
        crossed_since.reset();
        return open;
    }
    gate_interval = gate_interval > 0.0f
                        ? gate_interval + (interval_s - gate_interval) * GATE_SMOOTHING
                        : interval_s;
    const f32 fps = 1.0f / gate_interval;
    const bool next = open ? fps >= min_fps : fps >= min_fps + HYSTERESIS_FPS;
    if (next == open) {
        crossed_since.reset();
        return open;
    }
    const Clock::time_point now = Clock::now();
    if (!crossed_since) {
        crossed_since = now;
    }
    if (now - *crossed_since < (open ? PAUSE_AFTER : RESUME_AFTER)) {
        return open;
    }
    crossed_since.reset();
    LOG_INFO(Render_Vulkan, "Frame generation {} at {:.1f} real FPS (gate {:.0f}-{:.0f} FPS)",
             next ? "resumes" : "pauses", fps, min_fps, min_fps + HYSTERESIS_FPS);
    return open = next;
}
#endif

} // Anonymous namespace

Device CreateDevice(const vk::Instance& instance, const vk::InstanceDispatch& dld, VkSurfaceKHR surface) {
    const std::vector<VkPhysicalDevice> devices = instance.EnumeratePhysicalDevices();
    const u32 device_index = Settings::values.vulkan_device.GetValue();
    if (device_index >= u32(devices.size())) {
        LOG_ERROR(Render_Vulkan, "Invalid device index {}!", device_index);
        throw vk::Exception(VK_ERROR_INITIALIZATION_FAILED);
    }
    const vk::PhysicalDevice physical_device(devices[device_index], dld);
    return Device(*instance, physical_device, surface, dld);
}

RendererVulkan::RendererVulkan(Core::Frontend::EmuWindow& emu_window,
                               Tegra::MaxwellDeviceMemoryManager& device_memory_,
                               Tegra::GPU& gpu_,
                               std::unique_ptr<Core::Frontend::GraphicsContext> context_)
try
    : RendererBase(emu_window, std::move(context_))
    , device_memory(device_memory_)
    , gpu(gpu_)
    , library(OpenLibrary(context.get()))
    , dld()
#ifdef EGLANTINE_STREAMLINE
    , streamline_started(Streamline::Start(render_window.GetWindowInfo().render_surface))
#endif
    // Create raw Vulkan instance first
    , instance(CreateInstance(*library,
                            dld,
                            VK_API_VERSION_1_1,
                            render_window.GetWindowInfo().type,
                            Settings::values.renderer_debug.GetValue()))
    // Create debug messenger if debug is enabled
    , debug_messenger(Settings::values.renderer_debug ? CreateDebugUtilsCallback(instance)
                                                    : vk::DebugUtilsMessenger{})
    , address_messenger(AddressMap::Wanted() ? CreateAddressBindingCallback(instance, dld)
                                             : vk::DebugUtilsMessenger{})
    // Create surface
    , surface(CreateSurface(instance, render_window.GetWindowInfo()))
    , device(CreateDevice(instance, dld, *surface))
    , memory_allocator(device)
    , state_tracker()
    , scheduler(device, state_tracker)
    , swapchain(PresentationSurface(),
                device,
                scheduler,
               render_window.GetFramebufferLayout().width,
               render_window.GetFramebufferLayout().height,
               ChooseOutputFormat(device.GetPhysical(), *surface,
                                  render_window.GetWindowInfo().render_surface))
    , present_manager(instance,
                      render_window,
                      device,
                      memory_allocator,
                      scheduler,
                      swapchain,
                      surface)
    , blit_swapchain(device_memory,
                   device,
                   memory_allocator,
                   present_manager,
                   scheduler,
                   PresentFiltersForDisplay)
    , blit_capture(device_memory,
                   device,
                   memory_allocator,
                   present_manager,
                   scheduler,
                   PresentFiltersForDisplay)
    , blit_applet(device_memory,
                  device,
                  memory_allocator,
                  present_manager,
                  scheduler,
                  PresentFiltersForAppletCapture)
    , rasterizer(render_window, gpu, device_memory, device, memory_allocator, state_tracker, scheduler)
#ifdef HAS_LSFG
    , frame_gen(memory_allocator, scheduler)
#endif
{

    if (Settings::values.renderer_force_max_clock.GetValue() && device.ShouldBoostClocks()) {
        turbo_mode.emplace(instance, dld);
        scheduler.RegisterOnSubmit([this] { turbo_mode->QueueSubmitted(); });
    }

#ifdef HAS_RESHADE
    VideoCore::FxChain::Instance().LoadFromSettings();
#endif

    device_info = {
        .model = std::string{device.GetModelName()},
        .driver = device.GetDriverVersion() != 0
                      ? fmt::format("{} {}", device.GetVendorName(), GetDriverVersion(device))
                      : std::string{},
        .api = "Vulkan",
        .api_version = GetReadableVersion(device.ApiVersion()),
        .device_local_memory = device.GetDeviceLocalMemory(),
        .extensions = {device.GetAvailableExtensions().begin(),
                       device.GetAvailableExtensions().end()},
        .features =
            {
                {"geometry_shader", device.IsGeometryShaderSupported()},
                {"tessellation", device.IsTessellationSupported()},
                {"mesh_shader", device.IsExtMeshShaderSupported()},
                {"descriptor_buffer", device.IsExtDescriptorBufferSupported()},
                {"buffer_device_address", device.IsBufferDeviceAddressSupported()},
                {"push_descriptor", device.IsKhrPushDescriptorSupported()},
                {"vertex_input_dynamic_state", device.IsExtVertexInputDynamicStateSupported()},
                {"extended_dynamic_state", device.IsExtExtendedDynamicStateSupported()},
                {"transform_feedback", device.IsExtTransformFeedbackSupported()},
                {"conservative_rasterization", device.IsExtConservativeRasterizationSupported()},
                {"line_rasterization", device.IsExtLineRasterizationSupported()},
                {"depth_clip_control", device.IsExtDepthClipControlSupported()},
                {"shader_float_controls", device.IsKhrShaderFloatControlsSupported()},
                {"subgroup_size_control", device.IsExtSubgroupSizeControlSupported()},
                {"vulkan_memory_model", device.IsVulkanMemoryModelSupported()},
                {"cooperative_hmma", device.IsCooperativeHmmaSupported()},
                {"sparse_binding", device.IsSparseBindingSupported()},
                {"optimal_astc", device.IsOptimalAstcSupported()},
                {"optimal_bcn", device.IsOptimalBcnSupported()},
                {"formatless_image_load", device.IsFormatlessImageLoadSupported()},
                {"pipeline_binary", device.IsKhrPipelineBinarySupported()},
            },
    };
    Report();
} catch (const vk::Exception& exception) {
    LOG_ERROR(Render_Vulkan, "Vulkan initialization failed with error: {}", exception.what());
    throw std::runtime_error{fmt::format("Vulkan initialization error {}", exception.what())};
}

RendererVulkan::~RendererVulkan() {
    scheduler.RegisterOnSubmit([] {});
#ifdef HAS_FLYHIGH
    frame_gen.DrainFlyHighSubmissions();
#endif
    void(device.GetLogical().WaitIdle());
}

void RendererVulkan::Composite(std::span<const Tegra::FramebufferConfig> framebuffers) {
    if (VideoCommon::GpuSplit::LendsToRender()) [[unlikely]] {
        VideoCommon::GpuSplit::Get().LendRender([&] { Composite(framebuffers); });
        return;
    }
    const bool trace = Common::DkbFrameTrace::Enabled();
    const auto entered = trace ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
    SCOPE_EXIT {
        render_window.OnFrameDisplayed();
    };
#ifdef EGLANTINE_STREAMLINE
    // DLSS Frame Generation: this guest frame ends here, presented or not.
    Streamline::FrameGenBeginFrame();
    SCOPE_EXIT {
        Streamline::FrameGenNextFrame();
    };
#endif

    RenderAppletCaptureLayer(framebuffers);

    if (!render_window.IsShown()) {
        return;
    }

    if (VideoCommon::StutterTrace::Enabled()) {
        VideoCommon::StutterTrace::OnPresent();
    }
    RenderScreenshot(framebuffers);
    const auto acquiring = trace ? std::chrono::steady_clock::now()
                                 : std::chrono::steady_clock::time_point{};
    Frame* frame = [this] {
        const VideoCommon::Nx2Profile::Scope scope{VideoCommon::Nx2Profile::Zone::Present};
        return present_manager.GetRenderFrame();
    }();
    const auto acquired = trace ? std::chrono::steady_clock::now()
                                : std::chrono::steady_clock::time_point{};

    const HdrPresent output = UpdateHdrPresent();
    frame->color_space = output.color_space;

    scheduler.RequestOutsideRenderPassOperationContext();
    blit_swapchain.DrawToFrame(device, rasterizer, frame, framebuffers,
                              render_window.GetFramebufferLayout(),
                              present_manager.SwapchainImageCount(), output_format.format, output);

#ifdef HAS_LSFG
    void(frame_gen.WantedGenerations(present_manager.MaxExtraFrames(),
                                     present_manager.FreeFrames(),
                                     present_manager.TakeBlockedTime()));

    // Before Process: a paused gate also skips the frame generation GPU work.
    const bool gate_open = FrameGenGateOpen(frame_gen.FrameInterval());
    // Where the game's image lies in the frame, for frame generation with its motion vectors.
    FrameGenScreen game_screen{};
    if (framebuffers.size() == 1 && framebuffers.front().width != 0 &&
        framebuffers.front().height != 0) {
        const Tegra::FramebufferConfig& framebuffer = framebuffers.front();
        const auto screen = render_window.GetFramebufferLayout().screen;
        const auto crop =
            Tegra::NormalizeCrop(framebuffer, framebuffer.width, framebuffer.height);
        game_screen = FrameGenScreen{
            .rect{
                .offset = {static_cast<s32>(screen.left), static_cast<s32>(screen.top)},
                .extent = {screen.GetWidth(), screen.GetHeight()},
            },
            .crop = {crop.left, crop.top, crop.right, crop.bottom},
        };
    }
    frame_gen.Process(device, frame, frame->image_format, GuestExtent(framebuffers), gate_open,
                      rasterizer.FrameGenInputs(), game_screen);

    const size_t generated_frames = frame_gen.GeneratedFrameCount();
    // Each generated frame keeps the screen for an equal share of the real frame interval. Sent
    // back to back, a high refresh rate display shows it for one refresh only.
    const auto spacing = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::duration<f32>(std::min(frame_gen.FrameInterval(), 0.1f) /
                                   static_cast<f32>(generated_frames + 1)));
    const u32 game_frame_presents = static_cast<u32>(generated_frames) + 1;
    frame->game_frame_presents = game_frame_presents;
    for (size_t generation = 0; generation < generated_frames; ++generation) {
        Frame* generated = present_manager.GetRenderFrame();
        generated->color_space = output.color_space;
        generated->present_spacing = spacing;
        generated->game_frame_presents = game_frame_presents;
        blit_swapchain.PrepareFrame(device, generated, render_window.GetFramebufferLayout());
        const VkSemaphore wait_semaphore = frame_gen.GenerateInto(device, generated, generation);
        const u64 gen_tick = scheduler.Flush(*generated->render_ready, wait_semaphore);
        frame_gen.NoteGeneratedSubmitTick(gen_tick);
        present_manager.Present(generated);
    }
#endif

    if (const auto mark = scheduler.NextFrameMark(); mark != Scheduler::FrameMark::None) {
        scheduler.MarkFrameEnd(++trace_frame, mark);
    }
    scheduler.MarkGpu(Scheduler::GpuMark::Present);
    {
        static auto last_split_log = std::chrono::steady_clock::now();
        const auto now_split = std::chrono::steady_clock::now();
        if (now_split - last_split_log >= std::chrono::seconds{10}) {
            const double secs =
                std::chrono::duration<double>(now_split - last_split_log).count();
            last_split_log = now_split;
            const auto split = scheduler.TakeGpuSplit();
            const auto busy_ms = scheduler.GpuBusyMs();
            scheduler.RequestGpuBusySample();
            if (split.frames != 0) {
                LOG_INFO(Render_Vulkan,
                         "Nx2Summary perf: {:.1f} s, {} frames, GPU ms/frame pre {:.2f} upscale "
                         "{:.2f} (max {:.2f}) post {:.2f} (total {:.2f} ms, {:.1f} GPU fps, busy {})",
                         secs, split.frames, split.pre_ms, split.upscale_ms, split.upscale_max_ms,
                         split.post_ms, split.pre_ms + split.upscale_ms + split.post_ms,
                         (split.pre_ms + split.upscale_ms + split.post_ms) > 0.0
                             ? 1000.0 / (split.pre_ms + split.upscale_ms + split.post_ms)
                             : 0.0,
                         busy_ms ? fmt::format("{:.2f} ms", *busy_ms) : std::string{"n/a"});
            }
        }
    }
    scheduler.Flush(*frame->render_ready);
    {
        const Common::Rectangle<u32>& screen = render_window.GetFramebufferLayout().screen;
        frame->amd_guest_rect = VkRect2D{
            .offset = {static_cast<s32>(screen.left), static_cast<s32>(screen.top)},
            .extent = {screen.GetWidth(), screen.GetHeight()},
        };
    }
#ifdef EGLANTINE_STREAMLINE
    {
        const Streamline::FrameGenFrame ended = Streamline::FrameGenEndFrame();
        const Common::Rectangle<u32>& screen = render_window.GetFramebufferLayout().screen;
        frame->frame_gen = Streamline::FrameGenSession();
        frame->frame_gen_frame = ended;
        frame->guest_rect = VkRect2D{
            .offset = {static_cast<s32>(screen.left), static_cast<s32>(screen.top)},
            .extent = {screen.GetWidth(), screen.GetHeight()},
        };
    }
#endif

    const auto presenting = trace ? std::chrono::steady_clock::now()
                                  : std::chrono::steady_clock::time_point{};
    {
        const VideoCommon::Nx2Profile::Scope scope{VideoCommon::Nx2Profile::Zone::Present};
        present_manager.Present(frame);
    }
    const auto presented = trace ? std::chrono::steady_clock::now()
                                 : std::chrono::steady_clock::time_point{};
#ifdef HAS_LSFG
    scheduler.DispatchWork();
#endif

    gpu.RendererFrameEndNotify();
    rasterizer.TickFrame();
    if (trace) {
        const auto end = std::chrono::steady_clock::now();
        const auto ms = [](auto duration) {
            return std::chrono::duration<double, std::milli>(duration).count();
        };
        if (trace_cpu_rate.Ready(end)) {
            LOG_INFO(Render_Vulkan,
                     "DKB renderer renderer_frame={} host_pacing_mode={} vsync_mode={} "
                     "cpu_frame_wall_ms={:.3f} "
                     "cpu_composite_wall_ms={:.3f} capture_wall_ms={:.3f} "
                     "acquire_frame_wall_ms={:.3f} record_submit_wall_ms={:.3f} "
                     "present_call_wall_ms={:.3f} frame_end_wall_ms={:.3f}",
                     trace_frame, static_cast<int>(Settings::HostFramePacingMode()),
                     static_cast<int>(Settings::values.vsync_mode.GetValue()),
                     trace_last_frame == std::chrono::steady_clock::time_point{}
                         ? -1.0 : ms(entered - trace_last_frame),
                     ms(end - entered), ms(acquiring - entered), ms(acquired - acquiring),
                     ms(presenting - acquired), ms(presented - presenting), ms(end - presented));
        }
        trace_last_frame = entered;
    }
}

HdrPresent RendererVulkan::UpdateHdrPresent() {
    const auto& monitor = Common::DisplayHdrMonitor::Instance();
    const u64 key = (monitor.Generation() << 8) |
                    (u64{static_cast<u8>(Settings::values.hdr_mode.GetValue())} << 4) |
                    static_cast<u8>(Settings::values.hdr_swapchain.GetValue());
    const u32 luminance_key = (u32{Settings::values.hdr_peak_luminance.GetValue()} << 16) |
                              Settings::values.hdr_reference_white.GetValue();
    if (key == output_format_key && luminance_key == output_luminance_key) {
        return {output_format.colorSpace, output_reference_white, output_peak};
    }
    output_format_key = key;
    output_luminance_key = luminance_key;
    const auto previous = output_format;
    output_format = ChooseOutputFormat(device.GetPhysical(), *surface,
                                       render_window.GetWindowInfo().render_surface);
    const auto told = CaptureHdrPresent();
    output_reference_white = told.reference_white;
    output_peak = told.peak;
    if (previous.format != output_format.format ||
        previous.colorSpace != output_format.colorSpace) {
        if (output_format.colorSpace != VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            LOG_INFO(Render_Vulkan,
                     "HDR output: {} {}, reference white {} nits, peak {} nits. Anti-aliasing, "
                     "post-processing and upscaling filters are off",
                     string_VkFormat(output_format.format),
                     string_VkColorSpaceKHR(output_format.colorSpace), output_reference_white,
                     output_peak);
        } else {
            LOG_INFO(Render_Vulkan, "HDR output: SDR {}", string_VkFormat(output_format.format));
        }
    }
    return {output_format.colorSpace, output_reference_white, output_peak};
}

HdrPresent RendererVulkan::CaptureHdrPresent() const {
    // The luminances the game was told (nx2:vi2 QueryDisplayHdrStatus / PaperWhite).
    const auto told = Common::ResolveHdrOutput(Common::DisplayHdrMonitor::Instance().Current(),
                                               Settings::HdrMode::On,
                                               Settings::values.hdr_peak_luminance.GetValue(),
                                               Settings::values.hdr_reference_white.GetValue());
    return {VK_COLOR_SPACE_SRGB_NONLINEAR_KHR, static_cast<f32>(told.reference_white),
            static_cast<f32>(told.peak_luminance)};
}

VkSurfaceKHR RendererVulkan::PresentationSurface() {
#ifdef EGLANTINE_STREAMLINE
    // DLSS-G looks the window up by the swapchain's surface: replace the surface made before the
    // device with one made through Streamline, for the same window. Present support stays valid,
    // as it belongs to the window and the queue family.
    const auto& window_info = render_window.GetWindowInfo();
    if (Streamline::FrameGenSession()) {
        const VkSurfaceKHR registered =
            window_info.type == Core::Frontend::WindowSystemType::Windows
                ? Streamline::CreateFrameGenSurface(*instance, window_info.render_surface)
                : VK_NULL_HANDLE;
        if (registered) {
            surface = vk::SurfaceKHR(registered, *instance, instance.Dispatch());
        } else {
            Streamline::DisableFrameGen("Streamline could not make the window's surface");
        }
    }
#endif
    return *surface;
}

void RendererVulkan::Report() const {
    using namespace Common::Literals;

    const std::string api_version = GetReadableVersion(device.ApiVersion());

    const std::string extensions = BuildCommaSeparatedExtensions(device.GetAvailableExtensions());

    const auto available_vram = static_cast<f64>(device.GetDeviceLocalMemory()) / f64{1_GiB};

    LOG_INFO(Render_Vulkan, "Driver: {} {}", device.GetVendorName(), GetDriverVersion(device));
    LOG_INFO(Render_Vulkan, "Device: {}", device_info.model);
    LOG_INFO(Render_Vulkan, "Vulkan: {}", api_version);
    LOG_INFO(Render_Vulkan, "Available VRAM: {:.2f} GiB", available_vram);
    if (VideoCommon::RenderTrace::Enabled()) {
        LOG_INFO(Render_Vulkan, "Render trace enabled: interval=600 frames, log_filter={}",
                 Settings::values.log_filter.GetValue());
    }
    LOG_DEBUG(Render_Vulkan,
              "Render trace capabilities: geometry_shader={} transform_feedback={} "
              "geometry_streams={} mesh_shader={}",
              device.GetPhysical().GetFeatures().geometryShader, device.IsExtTransformFeedbackSupported(),
              device.AreTransformFeedbackGeometryStreamsSupported(), device.IsExtMeshShaderSupported());
}

vk::Buffer RendererVulkan::RenderToBuffer(std::span<const Tegra::FramebufferConfig> framebuffers,
                                          const Layout::FramebufferLayout& layout, VkFormat format,
                                          VkDeviceSize buffer_size) {
    auto& frame = screenshot_frame;
    auto dst_buffer = CreateWrappedBuffer(memory_allocator, buffer_size, MemoryUsage::Download);
    blit_capture.DrawToFrame(device, rasterizer, &frame, framebuffers, layout, 1, format,
                             CaptureHdrPresent());

    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([&](vk::CommandBuffer cmdbuf) {
        DownloadColorImage(cmdbuf, *frame.image, *dst_buffer,
                           VkExtent3D{layout.width, layout.height, 1});
    });

    // Ensure the copy is fully completed before saving the capture
    scheduler.Finish();

    // Copy backing image data to the capture buffer
    dst_buffer.Invalidate();
    return dst_buffer;
}

void RendererVulkan::RenderScreenshot(std::span<const Tegra::FramebufferConfig> framebuffers) {
    if (!renderer_settings.screenshot_requested) {
        return;
    }

    const auto screenshot_layers = Tegra::FilterLayerStack(
        framebuffers, renderer_settings.screenshot_layer_stack, screenshot_layer_scratch);

    const auto& layout{renderer_settings.screenshot_framebuffer_layout};
    const u32 max_dim = device.GetPhysical().GetProperties().limits.maxImageDimension2D;
    if (layout.width == 0 || layout.height == 0 || layout.width > max_dim ||
        layout.height > max_dim) {
        LOG_ERROR(Render_Vulkan,
                  "Screenshot dimensions {}x{} exceed maxImageDimension2D ({}); skipping",
                  layout.width, layout.height, max_dim);
        renderer_settings.screenshot_requested = false;
        return;
    }
    const auto dst_buffer = RenderToBuffer(
        screenshot_layers, layout, VK_FORMAT_B8G8R8A8_UNORM,
        static_cast<VkDeviceSize>(layout.width) * static_cast<VkDeviceSize>(layout.height) * 4);

    std::memcpy(renderer_settings.screenshot_bits, dst_buffer.Mapped().data(),
                dst_buffer.Mapped().size());
    renderer_settings.screenshot_complete_callback(false);
    renderer_settings.screenshot_requested = false;
}

std::vector<u8> RendererVulkan::GetAppletCaptureBuffer() {
    if (VideoCommon::GpuSplit::LendsToRender()) [[unlikely]] {
        std::vector<u8> lent;
        VideoCommon::GpuSplit::Get().LendRender([&] { lent = GetAppletCaptureBuffer(); });
        return lent;
    }
    using namespace VideoCore::Capture;

    std::vector<u8> out(VideoCore::Capture::TiledSize);

    const Frame& applet_frame = applet_frames[latest_applet];
    if (!applet_frame.image) {
        return out;
    }

    const auto dst_buffer =
        CreateWrappedBuffer(memory_allocator, VideoCore::Capture::TiledSize, MemoryUsage::Download);

    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([&](vk::CommandBuffer cmdbuf) {
        DownloadColorImage(cmdbuf, *applet_frame.image, *dst_buffer, CaptureImageExtent);
    });

    // Ensure the copy is fully completed before writing the capture
    scheduler.Finish();

    // Swizzle image data to the capture buffer
    dst_buffer.Invalidate();
    Tegra::Texture::SwizzleTexture(out, dst_buffer.Mapped(), BytesPerPixel, LinearWidth,
                                   LinearHeight, LinearDepth, BlockHeight, BlockDepth);

    return out;
}

void RendererVulkan::RenderAppletCaptureLayer(
    std::span<const Tegra::FramebufferConfig> framebuffers) {
    const auto capture_layers = Tegra::FilterLayerStack(
        framebuffers, Service::Nvnflinger::LayerStackId::LastFrame, applet_capture_layers);

    if (capture_layers.empty()) {
        return;
    }

    // Rotate the target along with the layer's descriptor sets. A single slot waits for
    // the previous submission on every frame, even when no applet requests a readback.
    const size_t next = (latest_applet + 1) % applet_frames.size();
    scheduler.RequestOutsideRenderPassOperationContext();
    blit_applet.DrawToFrame(device, rasterizer, &applet_frames[next], capture_layers,
                            VideoCore::Capture::Layout, applet_frames.size(), CaptureFormat,
                            CaptureHdrPresent());
    latest_applet = next;
}

#ifdef EGLANTINE_STREAMLINE
VideoCore::DlssStatus RendererVulkan::GetDlssStatus() const {
    return StreamlineDlssUpscaler::Status();
}
#endif

} // namespace Vulkan
