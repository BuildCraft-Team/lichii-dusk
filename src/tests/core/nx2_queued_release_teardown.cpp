// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <memory>

#include <catch2/catch_test_macros.hpp>

#include "common/literals.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/file_sys/program_metadata.h"
#include "core/frontend/emu_window.h"
#include "core/frontend/graphics_context.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/service/nvdrv/devices/nx2_stub_device.h"
#include "core/hle/service/nvdrv/nvdrv.h"
#include "tests/core/system_test_context.h"
#include "tests/video_core/null_rasterizer.h"
#include "video_core/gpu.h"
#include "video_core/host1x/host1x.h"
#include "video_core/renderer_base.h"

namespace {

class TeardownWindow final : public Core::Frontend::EmuWindow {
public:
    std::unique_ptr<Core::Frontend::GraphicsContext> CreateSharedContext() const override {
        return std::make_unique<Core::Frontend::GraphicsContext>();
    }
    bool IsShown() const override {
        return false;
    }
};

/// Counts the unmaps that reach it. The test owns it, so one that comes after the renderer is
/// gone is counted too instead of reading freed memory.
class UnmapCounter final : public NullRasterizer {
public:
    void InvalidateRegion(DAddr, u64, VideoCommon::CacheType) override {
        ++(renderer_alive ? while_alive : after_renderer);
    }

    bool renderer_alive{true};
    int while_alive{};
    int after_renderer{};
};

class CountingRenderer final : public VideoCore::RendererBase {
public:
    CountingRenderer(Core::Frontend::EmuWindow& window, UnmapCounter& rasterizer_)
        : RendererBase{window, window.CreateSharedContext()}, rasterizer{rasterizer_} {}
    ~CountingRenderer() override {
        rasterizer.renderer_alive = false;
    }

    void Composite(std::span<const Tegra::FramebufferConfig>) override {}
    std::vector<u8> GetAppletCaptureBuffer() override {
        return {};
    }
    VideoCore::RasterizerInterface* ReadRasterizer() override {
        return &rasterizer;
    }
    [[nodiscard]] std::string GetDeviceVendor() const override {
        return "Test";
    }

private:
    UnmapCounter& rasterizer;
};

} // namespace

// The GPU thread is the first to stop when a game closes, and services queue work until they
// close. A queued Switch 2 memory release then owns the closed session's heap mapping alone.
TEST_CASE("A Switch 2 memory release nobody ran unmaps before the renderer is destroyed",
          "[core][nvdrv][nx2_queued_release]") {
    using namespace Common::Literals;
    using namespace Service::Nvidia;
    using Devices::Nx2GpuMemoryRegistry;
    ScopedSystemTestContext environment;
    const auto backend = Settings::values.renderer_backend.GetValue();
    SCOPE_EXIT { Settings::values.renderer_backend.SetValue(backend); };
    Settings::values.renderer_backend.SetValue(Settings::RendererBackend::Null);

    TeardownWindow window;
    UnmapCounter unmaps;
    Core::System system;
    REQUIRE(system.Initialize());
    auto& kernel = system.Kernel();
    Kernel::KThread bootstrap{kernel};
    REQUIRE(Kernel::KThread::InitializeDummyThread(system, &bootstrap, nullptr).IsSuccess());
    kernel.SetCurrentEmuThread(&bootstrap);
    REQUIRE(system.InitializeForGpuReplay(window, 0) == Core::SystemResultStatus::Success);
    bool closed = false;
    const auto close_game = [&] {
        if (!closed) {
            closed = true;
            system.ShutdownMainProcess();
            kernel.SetCurrentEmuThread(nullptr);
            kernel.UnregisterKernelObject(&bootstrap);
        }
    };
    SCOPE_EXIT { close_game(); };
    system.GPU().BindRenderer(std::make_unique<CountingRenderer>(window, unmaps));

    // Without Start the commands stay queued as they do for a game closed while it loads.
    SECTION("closed while loading") {}
    SECTION("closed while running") {
        system.GPU().Start();
        system.GPU().NotifyShutdown();
    }

    // The driver maps a heap this big through one area, which the session and queued work own.
    constexpr u64 heap_size = 32_MiB;
    constexpr u64 mapped_size = 0x4000;
    auto* const process = Kernel::KProcess::Create(kernel);
    REQUIRE(process);
    REQUIRE(process->LoadFromMetadata(kernel, FileSys::ProgramMetadata::GetDefault(), 0x1000, {}, 0)
                .IsSuccess());
    Kernel::KProcess::Register(kernel, process);
    Kernel::KProcessAddress heap_start{};
    REQUIRE(process->GetPageTable().SetMaxHeapSize(heap_size).IsSuccess());
    REQUIRE(process->GetPageTable().SetHeapSize(&heap_start, heap_size).IsSuccess());
    const u64 heap = GetInteger(heap_start);

    auto module = std::make_unique<Module>(system);
    Devices::g_nx2_driver = true;
    auto& registry = Nx2GpuMemoryRegistry::Get();
    SCOPE_EXIT {
        module.reset();
        Devices::g_nx2_driver = false;
        registry.Reset();
    };
    auto& container = module->GetContainer();
    const auto session = container.OpenSession(process);
    REQUIRE(container.GetSession(session)->has_preallocated_area);
    const DeviceFD fd = module->Open("/dev/nvhost-as-gpu", session);
    Ioctl alloc_as_ex{};
    alloc_as_ex.group.Assign('A');
    alloc_as_ex.cmd.Assign(9);
    std::array<u8, 40> params{};
    REQUIRE(module->Ioctl1(fd, alloc_as_ex, params, params) == NvResult::Success);

    registry.Register(heap, mapped_size);
    REQUIRE(registry.DeviceAddressOf(heap));
    registry.Unmap(heap, mapped_size);
    registry.ReleaseBacking(heap, mapped_size);

    container.CloseSession(session);
    module.reset();
    process->Close(kernel);
    REQUIRE(unmaps.while_alive == 0);

    close_game();
    CHECK(unmaps.while_alive == 1);
    CHECK(unmaps.after_renderer == 0);
}
