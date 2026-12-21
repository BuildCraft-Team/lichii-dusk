# `lichii-dusk` Fork Patch Manifest (`dusk-v5-replatform`)

> **Upstream Base:** `zortos293/Lichii` (`nx2` @ `0d1788a1f`, PR #3666, 2026-12-20)
>
> Every custom commit in this fork is intentionally kept **thin, modular, and isolated** so weekly syncs with `zortos293/Lichii` stay conflict-free. Whenever upstream accepts or supersedes a row below, delete it on the next sync.

| # | Pillar / Commit | Files Touched | Why It Exists | Upstreamable? |
| - | --- | --- | --- | --- |
| 1 | `playDB-CNT` launcher env-var redirect | `src/core/internal_network/local_redirect.cpp` | Allows `Play Duskbloods.exe` to pass `EDEN_NX2_ONLINE_*` env vars without editing settings | Fork-specific |
| 2 | Native Plugin ABI (`EDEN_NX2_PLUGIN`, PR #13) | `src/core/plugin/*`, `tools/plugin_example/*`, `docs/Plugins.md`, `.github/workflows/plugin-host-tests.yml` + 12 small hooks | Opt-in C ABI for community online/instrumentation plugins (blocked from `nx2_switches.txt`) | Optional upstream PR |
| 3 | MinGW/Clang Switch 2 BLE + switches (`FRAMES_AHEAD=2/auto`, `EDEN_NX2_SWITCH2_BLE=0`, `EDEN_SEC_RESERVE`) | `src/input_common/drivers/switch2_ble_mingw.cpp`, `sdl_driver.cpp`, `nx2_gsv.h`, `nx2_frames_ahead.h`, `nx2_switches.h`, CMake | Switch 2 Pro Controller USB+BLE parity on MSYS2/MinGW builds; eliminates ~39 ms late-frame full drains on Duskbloods | **Yes — open upstream PR** |
| 4 | Low-accuracy query-report fence batching + `EDEN_NX2_SYNC_SUBMIT_LAG` | `src/video_core/fence_manager.h`, `nvhost_gpu.h/.cpp` | Splits `accurate_fence` from `delay_fence` so Low-accuracy query report fences batch via `DeferFlush()` instead of tearing render passes (-90% submits/s, -49% render passes/s on Duskbloods) while keeping fences non-stubbed | **Yes — open upstream PR** |
| 5 | Present FSR3 cross-frame race fix (-26 MB VRAM) + true separable Lanczos-3 | `present/fsr3.h/.cpp`, `host_shaders/present_lanczos.frag` | Fixes in-flight EASU/RCAS race, drops unused `m_prev_frame_image`, fixes broken Lanczos kernel | **Yes — open upstream PR** |
| 6 | Duskbloods Optical Flow game MV+depth + FlyHigh v0.15.3 zero-copy triple-buffered Vulkan interop + reversed-Z D24S8 upscaling + blit/copy barriers | `present/*`, `host_shaders/frame_gen_*.comp`, `flyhigh_library.*`, `vulkan_device.cpp`, `vk_master_semaphore.cpp`, `blit_image.cpp`, `vk_texture_cache.*`, `renderer_vulkan.cpp` | Uses Duskbloods' real motion vectors & reversed-Z D24S8 depth for Optical Flow; adds zero-copy 3-slot Vulkan interop on top of upstream's FlyHigh v0.15.3 (ABI 1.4, model v6s); fixes reversed-Z D24S8 in FSR 3.1 & DLSS; fixes self-copy and BlitColor barriers | **Yes — open upstream PRs** |
| 7 | Kernel TTAS `KSpinLock` + scheduler lock isolation + SSE2 `GpuSplit` write sets + exact swapchain copy + `applet_frames[2]` rotation | `k_spin_lock.cpp`, `global_scheduler_context.h`, `gpu_split.cpp`, `window_adapt_pass.cpp`, `vk_present_manager.cpp`, `renderer_vulkan.h/.cpp` | Pure CPU/GPU hot-path speedups not yet in upstream `nx2` | **Yes — open upstream PR** |
| 8 | Fast Delta Draw expansions (`ZCull`, `depth_bounds`, `sub_tiling_perf`, rebound handle-word reuse) | `fixed_pipeline_state.cpp`, `maxwell_3d.cpp`, `vk_graphics_pipeline.h/.cpp`, `vk_rasterizer.h/.cpp` | Keeps Duskbloods draws on the Fast Delta Draw path when handle constant buffers rebind with identical texture handles | **Yes — open upstream PR** |
| 9 | L1-resident WC-BAR-safe per-tick `RecentUniformCache` | `uniform_stream_reuse.h`, `buffer_cache_base.h`, `buffer_cache.h` | Rebinds small uniforms streamed earlier in the same tick across stages/slot swaps without reading back from WC BAR | **Yes — open upstream PR** |
| 10 | BuildCraft updater config, switches, branding & docs | `CMakeModules/GenerateSCMRev.cmake`, `CMakeLists.txt`, `update_installer.cpp`, `dist/nx2_switches.txt`, `dist/dusk_version.txt`, `README.md`, `README.en.md`, `lichii-dusk.png`, `FORK_PATCHES.md` | Points upstream's clean `#3347` updater at `BuildCraft-Team/lichii-dusk` and preserves `nx2_switches.txt` | Fork-specific |

## Dropped Because Upstream Now Ships Better Native Equivalents
- `aac02b19f` (`Merge NKrN2 perf-v4.2-unified`) + `P1`–`P19` fixes → superseded by upstream Phases 1–14 (`#3172`, `#3179`), PR `#3190` (upstream port of PR `#3166`), `#3191`, `#3206`–`#3246`, `#3300`, `#3336`, `#3629`, `#3650`–`#3658`.
- 1,200-line forked updater rewrite → replaced by upstream's `#3347` updater + 3-line `GenerateSCMRev.cmake` config.
- Old pre-`#1095`/`#1585`/`#1586`/`#1651` Duskbloods fallback switches.
