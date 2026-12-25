// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2015 Citra Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <atomic>
#include <bit>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include <set>
#include <span>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/assert.h"
#include "common/atomic_ops.h"
#include "common/common_types.h"
#include "common/heap_tracker.h"
#include "common/logging.h"
#include "common/page_table.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/swap.h"
#include "common/thread.h"
#ifdef HAS_HYPERVISOR
#include "core/arm/hypervisor/hv_vm.h"
#endif
#include "core/core.h"
#include "core/core_timing.h"
#include "core/device_memory.h"
#include "core/gpu_dirty_memory_manager.h"
#include "core/hardware_properties.h"
#include "core/hle/kernel/k_page_table.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/nx2_thread_stats.h"
#include "core/memory.h"
#include "core/read_trap_sequence.h"
#include "video_core/gpu.h"
#include "video_core/gpu_trace/recorder.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "core/tracked_page_generation.h"
#include "video_core/host1x/host1x.h"
#include "video_core/nx2_async_readback.h"
#include "video_core/nx2_fast_draw.h"
#include "video_core/rasterizer_download_area.h"

namespace Core::Memory {

u32& UnmappedReadFlag() {
    thread_local u32 flag{};
    return flag;
}

static inline bool AddressSpaceContains(const Common::PageTable& table, const Common::ProcessAddress addr, const std::size_t size) {
    const Common::ProcessAddress max_addr = 1ULL << table.GetAddressSpaceBits();
    return addr + size >= addr && addr + size <= max_addr;
}

// Implementation class used to keep the specifics of the memory subsystem hidden
// from outside classes. This also allows modification to the internals of the memory
// subsystem without needing to rebuild all files that make use of the memory interface.
struct Memory::Impl {
    explicit Impl(Core::System& system_) : system{system_} {
        const char* selective = std::getenv("EDEN_NX2_SELECTIVE_READ_TRAPS");
        // On by default again in v4.5 test 5: the stale reads behind its Duskbloods flicker (GPU
        // data left on a page a read disarmed) are trapped again in GetFlushArea.
        // EDEN_NX2_SELECTIVE_READ_TRAPS=0 turns it off (blanket reactive flushing).
        env_selective_read_traps = selective == nullptr || selective[0] != '0';
        const char* no_reactive = std::getenv("EDEN_NX2_NO_REACTIVE");
        env_nx2_no_reactive = no_reactive != nullptr && no_reactive[0] == '1';
        const char* sticky_ro = std::getenv("EDEN_NX2_STICKY_RO");
        env_sticky_ro_enabled = sticky_ro == nullptr || sticky_ro[0] != '0';
        const char* read_traps = std::getenv("EDEN_NX2_READ_TRAPS");
        env_read_traps_disabled = read_traps != nullptr && read_traps[0] == '0';
        RefreshFastmemPolicy();
    }

    void RefreshFastmemPolicy() noexcept {
        cached_is_switch2 = Settings::CurrentProgramIsSwitch2();
        cached_use_selective =
            env_selective_read_traps && cached_is_switch2 && !env_nx2_no_reactive;
        cached_suppress_blanket_reactive =
            (env_nx2_no_reactive || cached_use_selective) && cached_is_switch2;
        // Whenever cached_use_selective is true, cached_suppress_blanket_reactive is also true,
        // so reactive_flushing is guaranteed false.
        cached_use_sticky_ro = env_sticky_ro_enabled && cached_use_selective;
    }

    void SetCurrentPageTable(Kernel::KProcess& process,
                             [[maybe_unused]] Kernel::Svc::CreateProcessFlag flags) {
        current_page_table = &process.GetPageTable().GetImpl();
        RefreshFastmemPolicy();

        bool use_fastmem = process.IsApplication() && Settings::IsFastmemEnabled();
#ifdef HAS_HYPERVISOR
        using Flag = Kernel::Svc::CreateProcessFlag;
        if (True(flags & Flag::IsApplication) &&
            Settings::values.cpu_backend.GetValue() == Settings::CpuBackend::Hypervisor) {
            if (True(flags & Flag::Is64Bit) &&
                (flags & Flag::AddressSpaceMask) == Flag::AddressSpace64Bit &&
                !system.IsPoweredOn() && system.IsHypervisorAllowedForLoad() &&
                system.IsMulticore() && !system.DebuggerEnabled() &&
                Settings::values.cpu_clock.GetValue() == Settings::CpuClock::Normal &&
                !Settings::values.sync_core_speed.GetValue()) {
                hv_vm = HvVm::Create(system);
            }
            if (!hv_vm) {
                LOG_WARNING(Core_ARM, "Hypervisor unavailable for this guest or CPU configuration; "
                                      "using Dynarmic");
            }
        }
        use_fastmem = use_fastmem && !hv_vm;
#endif
#ifdef HAS_NCE
        use_fastmem = use_fastmem &&
                      (!system.DeviceMemory().buffer.IsDirectMapped() || process.UsesNativeExecution());
#endif
        if (use_fastmem) {
            current_page_table->fastmem_arena = system.DeviceMemory().buffer.VirtualBasePointer();
        } else {
            current_page_table->fastmem_arena = nullptr;
        }
        if (process.IsApplication()) {
            // Which GPU read-back mode runs, so every tester log shows it (flicker A/B lever).
            const bool reactive_setting = Settings::values.use_reactive_flushing.GetValue() ||
                                          Settings::values.force_reactive_flushing;
            LOG_INFO(HW_Memory,
                     "Nx2Summary read traps: {}, selective {} (EDEN_NX2_SELECTIVE_READ_TRAPS), "
                     "sticky RO {} (EDEN_NX2_STICKY_RO), reactive flushing setting {}{}",
                     ReadTrapsEnabled() ? "on" : "off", cached_use_selective,
                     cached_use_sticky_ro, reactive_setting,
                     cached_suppress_blanket_reactive && reactive_setting
                         ? " (overridden on Switch 2)"
                         : "");
        }

#ifdef __ANDROID__
        heap_tracker.emplace(system.DeviceMemory().buffer);
        host_buffer = std::addressof(*heap_tracker);
#else
        host_buffer = std::addressof(system.DeviceMemory().buffer);
#endif
#ifdef HAS_NATIVE_PAGE_PROTECTION
#ifdef HAS_HYPERVISOR
        if (hv_vm) {
#else
        if (process.UsesNativeExecution()) {
#endif
            nce_pages = std::make_unique<Common::SparseLargeVector<u32>>(
                u64{1} << (current_page_table->GetAddressSpaceBits() - LICHII_PAGEBITS));
        }
#endif
    }

    void MapMemoryRegion(Common::PageTable& page_table, Common::ProcessAddress base, u64 size,
                         Common::PhysicalAddress target, Common::MemoryPermission perms,
                         bool separate_heap) {
        ASSERT_MSG((size & LICHII_PAGEMASK) == 0, "non-page aligned size: {:016X}", size);
        ASSERT_MSG((base & LICHII_PAGEMASK) == 0, "non-page aligned base: {:016X}", GetInteger(base));
        ASSERT_MSG(target >= DramMemoryMap::Base, "Out of bounds target: {:016X}",
                   GetInteger(target));
#ifdef HAS_NATIVE_PAGE_PROTECTION
        std::unique_lock lock{nce_page_mutex, std::defer_lock};
        if (nce_pages) {
            lock.lock();
            const u64 first = GetInteger(base) >> LICHII_PAGEBITS;
            const u64 count = size >> LICHII_PAGEBITS;
            nce_pages->CommitRegion(first, first + count);
            for (u64 page = first; page < first + count; ++page) {
                nce_pages->GetUnchecked(page) = static_cast<u32>(perms);
            }
        }
#endif
        MapPages(page_table, base / LICHII_PAGESIZE, size / LICHII_PAGESIZE, target,
                 Common::PageType::Memory);

#ifdef HAS_HYPERVISOR
        if (hv_vm) {
            hv_vm->Map(GetInteger(base), GetInteger(target) - DramMemoryMap::Base, size, perms);
            return;
        }
#endif
        if (current_page_table->fastmem_arena) {
            std::scoped_lock lk{fastmem_protect_mutex};
            ClearFastmemRoRangeLocked(GetInteger(base), size, true);
            host_buffer->Map(GetInteger(base), GetInteger(target) - DramMemoryMap::Base, size, perms, separate_heap);
        }
    }

    void UnmapRegion(Common::PageTable& page_table, Common::ProcessAddress base, u64 size,
                     bool separate_heap) {
        ASSERT_MSG((size & LICHII_PAGEMASK) == 0, "non-page aligned size: {:016X}", size);
        ASSERT_MSG((base & LICHII_PAGEMASK) == 0, "non-page aligned base: {:016X}", GetInteger(base));
#ifdef HAS_NATIVE_PAGE_PROTECTION
        std::unique_lock lock{nce_page_mutex, std::defer_lock};
        if (nce_pages) {
            lock.lock();
            const u64 first = GetInteger(base) >> LICHII_PAGEBITS;
            nce_pages->ZeroRegion(first, first + (size >> LICHII_PAGEBITS));
        }
#endif
#ifdef HAS_HYPERVISOR
        if (hv_vm) {
            hv_vm->Unmap(GetInteger(base), size);
        }
#endif
        MapPages(page_table, base / LICHII_PAGESIZE, size / LICHII_PAGESIZE, 0,
                 Common::PageType::Unmapped);

        if (current_page_table->fastmem_arena) {
            std::scoped_lock lk{fastmem_protect_mutex};
            ClearFastmemRoRangeLocked(GetInteger(base), size, true);
            host_buffer->Unmap(GetInteger(base), size, separate_heap);
        }
    }

    void ProtectRegion(Common::PageTable& page_table, VAddr vaddr, u64 size,
                       Common::MemoryPermission perms) {
        ASSERT_MSG((size & LICHII_PAGEMASK) == 0, "non-page aligned size: {:016X}", size);
        ASSERT_MSG((vaddr & LICHII_PAGEMASK) == 0, "non-page aligned base: {:016X}", vaddr);

        if (!current_page_table->fastmem_arena
#ifdef HAS_HYPERVISOR
            && !hv_vm
#endif
        ) {
            return;
        }

#ifdef HAS_NATIVE_PAGE_PROTECTION
        if (nce_pages) {
            std::scoped_lock lock{nce_page_mutex};
            UpdateNceProtection(vaddr, size, [&](u32 state) {
                return (state & ~NceBaseMask) | static_cast<u32>(perms);
            });
            return;
        }
#endif

        u64 protect_bytes = 0, protect_begin = 0;

        current_page_table->entries.CommitRegion(vaddr >> LICHII_PAGEBITS, (vaddr + size) >> LICHII_PAGEBITS);
        for (u64 addr = vaddr; addr < vaddr + size; addr += LICHII_PAGESIZE) {
            const Common::PageType page_type = current_page_table->entries.GetUnchecked(addr >> LICHII_PAGEBITS).Type();
            switch (page_type) {
            case Common::PageType::RasterizerCachedMemory:
                if (protect_bytes > 0) {
                    std::scoped_lock lk{fastmem_protect_mutex};
                    ClearFastmemRoRangeLocked(protect_begin, protect_bytes, true);
                    host_buffer->Protect(protect_begin, protect_bytes, perms);
                    protect_bytes = 0;
                }
                break;
            default:
                if (protect_bytes == 0)
                    protect_begin = addr;
                protect_bytes += LICHII_PAGESIZE;
            }
        }

        if (protect_bytes > 0) {
            std::scoped_lock lk{fastmem_protect_mutex};
            ClearFastmemRoRangeLocked(protect_begin, protect_bytes, true);
            host_buffer->Protect(protect_begin, protect_bytes, perms);
        }
    }

    [[nodiscard]] u8* GetPointerFromRasterizerCachedMemory(u64 vaddr) const {
        if (u64 paddr = current_page_table->entries[vaddr >> LICHII_PAGEBITS].Pointer(true); paddr)
            return reinterpret_cast<u8*>(paddr) + vaddr;
        return {};
    }

    [[nodiscard]] u8* GetPointerFromDebugMemory(u64 vaddr) const {
        if (u64 paddr = current_page_table->entries[vaddr >> LICHII_PAGEBITS].Pointer(true); paddr)
            return reinterpret_cast<u8*>(paddr) + vaddr;
        return {};
    }

    u8 Read8(const Common::ProcessAddress addr) {
        return Read<u8>(addr);
    }

    u16 Read16(const Common::ProcessAddress addr) {
        if ((addr & 1) == 0) {
            return Read<u16_le>(addr);
        } else {
            const u32 a{Read<u8>(addr)};
            const u32 b{Read<u8>(addr + sizeof(u8))};
            return static_cast<u16>((b << 8) | a);
        }
    }

    u32 Read32(const Common::ProcessAddress addr) {
        if ((addr & 3) == 0) {
            return Read<u32_le>(addr);
        } else {
            const u32 a{Read16(addr)};
            const u32 b{Read16(addr + sizeof(u16))};
            return (b << 16) | a;
        }
    }

    bool Read32Acquire(const Common::ProcessAddress addr, u32& value) {
        value = 0;
        const u64 vaddr = GetInteger(addr);
        if (!current_page_table || (vaddr & 3) != 0) {
            return false;
        }
        auto* pointer = GetPointerImpl(vaddr, [] {}, [&] {
            HandleRasterizerDownload(vaddr, sizeof(u32));
        });
        if (!pointer) {
            return false;
        }
        u32_le actual{};
        static_cast<void>(Common::AtomicCompareAndSwap(reinterpret_cast<u32_le*>(pointer),
                                                     u32_le{0}, u32_le{0}, actual));
        value = actual;
        return true;
    }

    u64 Read64(const Common::ProcessAddress addr) {
        if ((addr & 7) == 0) {
            return Read<u64_le>(addr);
        } else {
            const u32 a{Read32(addr)};
            const u32 b{Read32(addr + sizeof(u32))};
            return (static_cast<u64>(b) << 32) | a;
        }
    }

    void Write8(const Common::ProcessAddress addr, const u8 data) {
        Write<u8>(addr, data);
    }

    void Write16(const Common::ProcessAddress addr, const u16 data) {
        if ((addr & 1) == 0) {
            Write<u16_le>(addr, data);
        } else {
            Write<u8>(addr, static_cast<u8>(data));
            Write<u8>(addr + sizeof(u8), static_cast<u8>(data >> 8));
        }
    }

    void Write32(const Common::ProcessAddress addr, const u32 data) {
        if ((addr & 3) == 0) {
            Write<u32_le>(addr, data);
        } else {
            Write16(addr, static_cast<u16>(data));
            Write16(addr + sizeof(u16), static_cast<u16>(data >> 16));
        }
    }

    void Write64(const Common::ProcessAddress addr, const u64 data) {
        if ((addr & 7) == 0) {
            Write<u64_le>(addr, data);
        } else {
            Write32(addr, static_cast<u32>(data));
            Write32(addr + sizeof(u32), static_cast<u32>(data >> 32));
        }
    }

    bool WriteExclusive8(const Common::ProcessAddress addr, const u8 data, const u8 expected) {
        return WriteExclusive<u8>(addr, data, expected);
    }

    bool WriteExclusive16(const Common::ProcessAddress addr, const u16 data, const u16 expected) {
        return WriteExclusive<u16_le>(addr, data, expected);
    }

    bool WriteExclusive32(const Common::ProcessAddress addr, const u32 data, const u32 expected) {
        return WriteExclusive<u32_le>(addr, data, expected);
    }

    bool WriteExclusive64(const Common::ProcessAddress addr, const u64 data, const u64 expected) {
        return WriteExclusive<u64_le>(addr, data, expected);
    }

    std::string ReadCString(Common::ProcessAddress vaddr, std::size_t max_length) {
        std::string string;
        string.reserve(max_length);
        for (std::size_t i = 0; i < max_length; ++i) {
            const char c = Read<s8>(vaddr);
            if (c == '\0') {
                break;
            }
            string.push_back(c);
            ++vaddr;
        }
        string.shrink_to_fit();
        return string;
    }

    template<typename F1, typename F2, typename F3>
    inline bool WalkBlock(const Common::ProcessAddress addr, const std::size_t size, F1&& on_unmapped, F2&& on_memory, F3&& on_rasterizer) {
        std::size_t offset = 0;
        if (!AddressSpaceContains(*current_page_table, addr, size)) {
            on_unmapped(offset, size, addr);
            return false;
        }
        std::size_t remaining_size = size;
        std::size_t page_index = addr >> LICHII_PAGEBITS;
        std::size_t page_offset = addr & LICHII_PAGEMASK;
        bool user_accessible = true;

        current_page_table->entries.CommitRegion(page_index, page_index + (size >> LICHII_PAGEBITS) + 1);
        while (remaining_size != 0) {
            const std::size_t copy_amount = (std::min)(std::size_t(LICHII_PAGESIZE) - page_offset, remaining_size);
            const auto current_vaddr = u64((page_index << LICHII_PAGEBITS) + page_offset);
            const auto [pointer, type, _] = current_page_table->entries.GetUnchecked(page_index).PointerTypeBlock();
            switch (type) {
            case Common::PageType::Unmapped: {
                user_accessible = false;
                on_unmapped(offset, copy_amount, current_vaddr);
                break;
            }
            case Common::PageType::Memory: {
                u8* mem_ptr = reinterpret_cast<u8*>(pointer + page_offset + (page_index << LICHII_PAGEBITS));
                on_memory(offset, copy_amount, mem_ptr);
                break;
            }
            case Common::PageType::DebugMemory: {
                u8* const mem_ptr = GetPointerFromDebugMemory(current_vaddr);
                on_memory(offset, copy_amount, mem_ptr);
                break;
            }
            case Common::PageType::RasterizerCachedMemory: {
                u8* const host_ptr = GetPointerFromRasterizerCachedMemory(current_vaddr);
                on_rasterizer(current_vaddr, offset, copy_amount, host_ptr);
                break;
            }
            default:
                UNREACHABLE();
            }
            page_index++;
            page_offset = 0;
            offset += copy_amount;
            remaining_size -= copy_amount;
        }
        return user_accessible;
    }

    bool ReadBlockImpl(const Common::ProcessAddress addr, void* buffer, const std::size_t size, bool unsafe) {
        return WalkBlock(addr, size,
        [addr, size, &buffer](const std::size_t offset, const std::size_t copy_amount, const Common::ProcessAddress current_vaddr) {
            LOG_ERROR(HW_Memory, "Unmapped @ {:#016x} (start address = {:#016x}, size = {})", GetInteger(current_vaddr), GetInteger(addr), size);
            std::memset(reinterpret_cast<u8*>(buffer) + offset, 0, copy_amount);
        },
        [&](const std::size_t offset, const std::size_t copy_amount, const u8* const ptr) {
            std::memcpy(reinterpret_cast<u8*>(buffer) + offset, ptr, copy_amount);
        },
        [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t copy_amount, const u8* const ptr) {
            if (!unsafe) {
                HandleRasterizerDownload(GetInteger(current_vaddr), copy_amount);
            }
            std::memcpy(reinterpret_cast<u8*>(buffer) + offset, ptr, copy_amount);
        });
    }

    /// Returns a host pointer to [addr, addr + size) if the whole range is backed by one linear
    /// host range, nullptr otherwise. Every page of such a range stores the same offset; block ids
    /// can't prove it, since equal ids at the ends say nothing about a page remapped in between.
    [[nodiscard]] u8* GetSpan(const VAddr addr, const std::size_t size) const noexcept {
        // An empty span at the exclusive end of the address space has no page-table entry.
        if (!AddressSpaceContains(*current_page_table, addr, size) ||
            addr >= (u64{1} << current_page_table->GetAddressSpaceBits())) {
            return nullptr;
        }
        const u64 first_page = addr >> LICHII_PAGEBITS;
        const u64 last_page = (addr + (size != 0 ? size - 1 : 0)) >> LICHII_PAGEBITS;
        const uintptr_t offset = current_page_table->entries[first_page].Pointer(true);
        for (u64 page = first_page + 1; page <= last_page; ++page) {
            if (current_page_table->entries[page].Pointer(true) != offset) {
                return nullptr;
            }
        }
        return GetPointerSilent(addr);
    }

    bool WriteBlockImpl(const Common::ProcessAddress addr, const void* buffer, const std::size_t size, bool unsafe) {
        const u64 generation = unsafe ? 0 : TrackedGeneration(GetInteger(addr), size);
        bool had_rasterizer_write = false;
        const bool result = WalkBlock(addr, size,
        [addr, size](const std::size_t offset, const std::size_t copy_amount, const Common::ProcessAddress current_vaddr) {
            LOG_ERROR(HW_Memory, "Unmapped @ {:#016x} (start address = {:#016x}, size = {})", GetInteger(current_vaddr), GetInteger(addr), size);
        },
        [&](const std::size_t offset, const std::size_t copy_amount, u8* const ptr) {
            std::memcpy(ptr, reinterpret_cast<u8 const*>(buffer) + offset, copy_amount);
        },
        [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t copy_amount, u8* const ptr) {
            if (!unsafe) {
                HandleRasterizerWrite(GetInteger(current_vaddr), copy_amount, ptr);
                had_rasterizer_write = true;
            } else {
                // The caches aren't told, but constant buffer data equal to memory must be.
                VideoCommon::Nx2FastDraw::BeginMemoryChange();
            }
            std::memcpy(ptr, reinterpret_cast<u8 const*>(buffer) + offset, copy_amount);
            EndRasterizerWrite();
            VideoCommon::GpuTrace::NoteCpuWrite(ptr, copy_amount);
        });
        if (had_rasterizer_write) [[unlikely]] {
            NoteStoredWrite(GetInteger(addr), size, generation);
        }
        return result;
    }

    bool ZeroBlock(const Common::ProcessAddress addr, const std::size_t size) {
        const u64 generation = TrackedGeneration(GetInteger(addr), size);
        bool had_rasterizer_write = false;
        const bool result = WalkBlock(addr, size,
        [addr, size](const std::size_t offset, const std::size_t copy_amount, const Common::ProcessAddress current_vaddr) {
            LOG_ERROR(HW_Memory, "Unmapped @ {:#016x} (start address = {:#016x}, size = {})", GetInteger(current_vaddr), GetInteger(addr), size);
        },
        [=](const std::size_t offset, const std::size_t copy_amount, u8* const ptr) {
            std::memset(ptr, 0, copy_amount);
        },
        [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t copy_amount, u8* const ptr) {
            HandleRasterizerWrite(GetInteger(current_vaddr), copy_amount, ptr);
            had_rasterizer_write = true;
            std::memset(ptr, 0, copy_amount);
            EndRasterizerWrite();
            VideoCommon::GpuTrace::NoteCpuWrite(ptr, copy_amount);
        });
        if (had_rasterizer_write) [[unlikely]] {
            NoteStoredWrite(GetInteger(addr), size, generation);
        }
        return result;
    }

    bool CopyBlock(Common::ProcessAddress dest_addr, Common::ProcessAddress src_addr, const std::size_t size) {
        return WalkBlock(dest_addr, size,
        [&](const std::size_t offset, const std::size_t copy_amount, const Common::ProcessAddress current_vaddr) {
            LOG_ERROR(HW_Memory, "Unmapped @ {:#016x} (start address = {:#016x}, size = {})", GetInteger(current_vaddr), GetInteger(src_addr), size);
            ZeroBlock(dest_addr + offset, copy_amount);
        },
        [&](const std::size_t offset, const std::size_t copy_amount, const u8* const ptr) {
            WriteBlockImpl(dest_addr + offset, ptr, copy_amount, false);
        },
        [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t copy_amount, u8* const ptr) {
            HandleRasterizerDownload(GetInteger(current_vaddr), copy_amount);
            WriteBlockImpl(dest_addr + offset, ptr, copy_amount, false);
        });
    }

    template <typename Callback>
    Result PerformCacheOperation(Common::ProcessAddress dest_addr, std::size_t size, Callback&& cb) {
        bool had_unmapped = false;
        WalkBlock(dest_addr, size,
            [&](const std::size_t offset, const std::size_t copy_amount, const Common::ProcessAddress current_vaddr) {
                LOG_ERROR(HW_Memory, "Unmapped @ {:#018X}", GetInteger(current_vaddr));
                had_unmapped = true;
            },
            [](const std::size_t offset, const std::size_t copy_amount, u8* const host_ptr) {},
            [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t copy_amount, u8* const host_ptr) { cb(current_vaddr, offset, copy_amount); }
        );
        return had_unmapped ? Kernel::ResultInvalidCurrentMemory : ResultSuccess;
    }

    Result InvalidateDataCache(Common::ProcessAddress dest_addr, std::size_t size) {
        auto on_rasterizer = [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t block_size) {
            // dc ivac: Invalidate to point of coherency
            // GPU flush -> CPU invalidate
            HandleRasterizerDownload(GetInteger(current_vaddr), block_size);
        };
        return PerformCacheOperation(dest_addr, size, on_rasterizer);
    }

    Result StoreDataCache(Common::ProcessAddress dest_addr, std::size_t size) {
        auto on_rasterizer = [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t block_size) {
            // dc cvac: Store to point of coherency
            // CPU flush -> GPU invalidate
            HandleRasterizerWrite(GetInteger(current_vaddr), block_size);
            EndRasterizerWrite();
        };
        return PerformCacheOperation(dest_addr, size, on_rasterizer);
    }

    Result FlushDataCache(Common::ProcessAddress dest_addr, std::size_t size) {
        auto on_rasterizer = [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t block_size) {
            // dc civac: Store to point of coherency, and invalidate from cache
            // CPU flush -> GPU invalidate
            HandleRasterizerWrite(GetInteger(current_vaddr), block_size);
            EndRasterizerWrite();
        };
        return PerformCacheOperation(dest_addr, size, on_rasterizer);
    }

    void MarkRegionDebug(u64 vaddr, u64 size, bool debug) {
        if (vaddr == 0 || !AddressSpaceContains(*current_page_table, vaddr, size)) {
            return;
        }

        if (current_page_table->fastmem_arena) {
            const auto perm{debug ? Common::MemoryPermission{}
                                  : Common::MemoryPermission::ReadWrite};
            std::scoped_lock lk{fastmem_protect_mutex};
            ClearFastmemRoRangeLocked(vaddr, size, true);
            host_buffer->Protect(vaddr, size, perm);
        }

        // Iterate over a contiguous CPU address space, marking/unmarking the region.
        // The region is at a granularity of CPU pages.

        const u64 num_pages = ((vaddr + size - 1) >> LICHII_PAGEBITS) - (vaddr >> LICHII_PAGEBITS) + 1;

        current_page_table->entries.CommitRegion(vaddr >> LICHII_PAGEBITS, (vaddr >> LICHII_PAGEBITS) + num_pages);
        for (u64 i = 0; i < num_pages; ++i, vaddr += LICHII_PAGESIZE) {
            auto& entry = current_page_table->entries.GetUnchecked(vaddr >> LICHII_PAGEBITS);
            const auto [pointer, type, block] = entry.PointerTypeBlock(true);
            if (debug) {
                // Switch page type to debug if now debug
                switch (type) {
                case Common::PageType::Unmapped:
                    ASSERT(false && "Attempted to mark unmapped pages as debug");
                    break;
                case Common::PageType::RasterizerCachedMemory:
                case Common::PageType::DebugMemory:
                    // Page is already marked.
                    break;
                case Common::PageType::Memory:
                    entry.MarkDebug(pointer, block);
                    break;
                default:
                    UNREACHABLE();
                }
            } else {
                // Switch page type to non-debug if now non-debug
                switch (type) {
                case Common::PageType::Unmapped:
                    ASSERT(false && "Attempted to mark unmapped pages as non-debug");
                    break;
                case Common::PageType::RasterizerCachedMemory:
                case Common::PageType::Memory:
                    // Don't mess with already non-debug or rasterizer memory.
                    break;
                case Common::PageType::DebugMemory: {
                    entry.Store(false, Common::PageType::Memory, block, pointer);
                    break;
                }
                default:
                    UNREACHABLE();
                }
            }
        }
    }

    void RasterizerMarkRegionCached(u64 vaddr, u64 size, bool cached) {
        if (vaddr == 0 || size == 0 || !AddressSpaceContains(*current_page_table, vaddr, size)) {
            return;
        }

        const u64 first_page = vaddr >> LICHII_PAGEBITS;
        const u64 page_end = ((vaddr + size - 1) >> LICHII_PAGEBITS) + 1;
        const u64 num_pages = page_end - first_page;
        const auto update_single_entry = [&](Common::PageTable::PageEntryData& entry) {
            if (cached) {
                // Switch page type to cached if now cached
                switch (entry.Type()) {
                case Common::PageType::Unmapped:
                    // It is not necessary for a process to have this region mapped into its
                    // address space, for example, a system module need not have a VRAM mapping.
                    break;
                case Common::PageType::DebugMemory:
                case Common::PageType::Memory:
                    entry.MarkRasterizerCached();
                    break;
                case Common::PageType::RasterizerCachedMemory:
                    // There can be more than one GPU region mapped per CPU region, so it's
                    // common that this area is already marked as cached.
                    break;
                default:
                    UNREACHABLE();
                }
            } else {
                // Single load on uncache: fuse Type() + PointerTypeBlock(true).
                const auto [ptr, page_type, block] = entry.PointerTypeBlock(true);
                switch (page_type) {
                case Common::PageType::Unmapped: // NOLINT(bugprone-branch-clone)
                    // It is not necessary for a process to have this region mapped into its
                    // address space, for example, a system module need not have a VRAM mapping.
                    break;
                case Common::PageType::DebugMemory:
                case Common::PageType::Memory:
                    // There can be more than one GPU region mapped per CPU region, so it's
                    // common that this area is already unmarked as cached.
                    break;
                case Common::PageType::RasterizerCachedMemory: {
                    if (ptr == 0) {
                        // It's possible that this function has been called while updating the
                        // pagetable after unmapping a VMA. In that case the underlying VMA will
                        // no longer exist, and we should just leave the pagetable entry blank.
                        entry.Store(false, Common::PageType::Unmapped, block, 0,
                                    std::memory_order_release);
                    } else {
                        entry.Store(false, Common::PageType::Memory, block, ptr,
                                    std::memory_order_release);
                    }
                    break;
                }
                default:
                    UNREACHABLE();
                }
            }
        };
        const auto update_page_table_entries = [&]() {
            if (num_pages == 1) [[likely]] {
                if (!current_page_table->entries.IsCommittedPage(first_page)) [[unlikely]] {
                    current_page_table->entries.CommitRegion(first_page, first_page + 1);
                }
                update_single_entry(current_page_table->entries.GetUnchecked(first_page));
            } else {
                static_assert(std::has_single_bit(sizeof(Common::PageTable::PageEntryData)));
                constexpr size_t entry_shift =
                    std::countr_zero(sizeof(Common::PageTable::PageEntryData));
                const u64 first_host_page = (first_page << entry_shift) >> Common::HostPageBits;
                const u64 last_host_page = ((page_end - 1) << entry_shift) >> Common::HostPageBits;
                if (first_host_page != last_host_page ||
                    !current_page_table->entries.IsCommittedPage(first_page)) [[unlikely]] {
                    current_page_table->entries.CommitRegion(first_page, page_end);
                }
                for (u64 page = first_page; page < page_end; ++page) {
                    update_single_entry(current_page_table->entries.GetUnchecked(page));
                }
            }
        };

#ifdef HAS_NATIVE_PAGE_PROTECTION
        std::unique_lock lock{nce_page_mutex, std::defer_lock};
        if (nce_pages) {
            lock.lock();
            const u64 begin = vaddr & ~LICHII_PAGEMASK;
            const u64 end = Common::AlignUp(vaddr + size, LICHII_PAGESIZE);
            UpdateNceProtection(begin, end - begin, [&](u32 state) {
                if (!cached) {
                    return (state & NceCached) != 0
                               ? (state & ~(NceCached | NceReadReady)) + NceCacheGeneration
                               : state;
                }
                if ((state & NceCached) == 0) {
                    return (state | NceCached) + NceCacheGeneration;
                }
                return state;
            });
            update_page_table_entries();
        } else
#endif
        if (current_page_table->fastmem_arena) {
            if (cached) {
                if (cached_use_sticky_ro) [[likely]] {
                    const bool all_host_ro = num_pages == 1
                                                 ? IsHostRoSinglePage(first_page)
                                                 : AllHostRoLockFree(first_page, page_end);
                    if (!all_host_ro) {
                        std::scoped_lock lk{fastmem_protect_mutex};
                        u64 run_begin = 0;
                        u64 run_pages = 0;
                        const auto flush_ro_run = [&] {
                            if (run_pages > 0) {
                                host_buffer->Protect(run_begin << LICHII_PAGEBITS,
                                                     run_pages << LICHII_PAGEBITS,
                                                     Common::MemoryPermission::Read);
                                SetHostRoRangeLocked(run_begin, run_begin + run_pages);
                                run_pages = 0;
                            }
                        };
                        for (u64 page = first_page; page < page_end; ++page) {
                            const size_t l1 = static_cast<size_t>(page >> ARMED_L1_SHIFT);
                            bool already_ro = false;
                            if (l1 < ARMED_L1_COUNT) [[likely]] {
                                const FastmemRoL2* const l2 =
                                    fastmem_ro_l1[l1].load(std::memory_order_relaxed);
                                if (l2) {
                                    const size_t w = static_cast<size_t>((page >> 6) & 1023);
                                    already_ro =
                                        (l2->words[w].host_ro.load(std::memory_order_relaxed) &
                                         (u64{1} << (page & 63))) != 0;
                                }
                            }
                            if (already_ro) {
                                flush_ro_run();
                            } else {
                                if (run_pages == 0) {
                                    run_begin = page;
                                }
                                ++run_pages;
                            }
                        }
                        flush_ro_run();
                    }
                    ProtectArmedPages(vaddr, size);
                } else {
                    const bool reactive_flushing =
                        !cached_suppress_blanket_reactive &&
                        (Settings::values.use_reactive_flushing.GetValue() ||
                         Settings::values.force_reactive_flushing);
                    const Common::MemoryPermission perm =
                        reactive_flushing ? Common::MemoryPermission{}
                                          : Common::MemoryPermission::Read;
                    {
                        std::scoped_lock lk{fastmem_protect_mutex};
                        ClearFastmemRoRangeLocked(vaddr, size, false);
                        host_buffer->Protect(vaddr, size, perm);
                    }
                    if (perm != Common::MemoryPermission{}) {
                        ProtectArmedPages(vaddr, size);
                    }
                }
                update_page_table_entries();
            } else {
                // Pages that stay read-only on the host and have no read trap need only their
                // table entries changed, as for any page uncached often. That takes no lock:
                // read_trap_sequence tells whether RasterizerArmReadTraps may have read the
                // entries from before, and then the locked path below repairs what it did. Until
                // then such a page is Memory without host access: an access faults and is served
                // through the entry's own pointer, like any slow access.
                if (cached_use_sticky_ro) [[likely]] {
                    const u64 begun = read_trap_sequence.Begin();
                    if (ReadTrapSequence::Quiet(begun) &&
                        !AnyArmedInRangeLockFree(first_page, page_end) &&
                        (num_pages == 1 ? CanSkipUncacheStickyRoSinglePage(first_page)
                                        : AllStickyUnarmedRoLockFree(first_page, page_end)))
                        [[likely]] {
                        update_page_table_entries();
                        if (read_trap_sequence.Unchanged(begun)) [[likely]] {
                            return;
                        }
                    }
                }
                // Lock order: read_trap_mutex -> fastmem_protect_mutex -> fastmem_ro_alloc_mutex.
                // Hold fastmem_protect_mutex across host_buffer->Protect and
                // update_page_table_entries() so RasterizerArmReadTraps cannot observe a stale
                // RasterizerCachedMemory PTE and leave a PageType::Memory page PAGE_NOACCESS.
                std::unique_lock read_trap_lock{read_trap_mutex, std::defer_lock};
                if (AnyArmedInRangeLockFree(first_page, page_end)) {
                    read_trap_lock.lock();
                }
                std::unique_lock protect_lock{fastmem_protect_mutex};
                if (!read_trap_lock.owns_lock() &&
                    AnyArmedInRangeLockFree(first_page, page_end)) [[unlikely]] {
                    protect_lock.unlock();
                    read_trap_lock.lock();
                    protect_lock.lock();
                }
                if (cached_use_sticky_ro) [[likely]] {
                    const bool skip_uncache =
                        !read_trap_lock.owns_lock() &&
                        (num_pages == 1 ? CanSkipUncacheStickyRoSinglePage(first_page)
                                        : AllStickyUnarmedRoLockFree(first_page, page_end));
                    if (!skip_uncache) {
                        u64 run_begin = 0;
                        u64 run_pages = 0;
                        const auto flush_rw_run = [&] {
                            if (run_pages > 0) {
                                host_buffer->Protect(run_begin << LICHII_PAGEBITS,
                                                     run_pages << LICHII_PAGEBITS,
                                                     Common::MemoryPermission::ReadWrite);
                                run_pages = 0;
                            }
                        };
                        for (u64 page = first_page; page < page_end; ++page) {
                            const size_t l1 = static_cast<size_t>(page >> ARMED_L1_SHIFT);
                            bool keep_sticky_ro = false;
                            if (l1 < ARMED_L1_COUNT && !IsPageArmedLockFree(page)) [[likely]] {
                                FastmemRoL2* const l2 = GetOrAllocFastmemRoL2(l1);
                                const size_t w = static_cast<size_t>((page >> 6) & 1023);
                                const u64 bit = u64{1} << (page & 63);
                                auto& word = l2->words[w];
                                const u64 ro = word.host_ro.load(std::memory_order_relaxed);
                                const u64 s1 = word.seen_1.load(std::memory_order_relaxed);
                                if ((ro & bit) != 0 && (s1 & bit) != 0) {
                                    if ((word.sticky_unarmed_ro.load(std::memory_order_relaxed) &
                                         bit) == 0) {
                                        word.sticky_unarmed_ro.fetch_or(bit,
                                                                        std::memory_order_release);
                                    }
                                    keep_sticky_ro = true;
                                } else {
                                    // Advance 2-bit hysteresis: 00 -> 01 -> 10 (sticky after 2 uncaches)
                                    const u64 s0 = word.seen_0.load(std::memory_order_relaxed);
                                    if ((s1 & bit) == 0) {
                                        if ((s0 & bit) == 0) {
                                            word.seen_0.store(s0 | bit, std::memory_order_relaxed);
                                        } else {
                                            word.seen_0.store(s0 & ~bit, std::memory_order_relaxed);
                                            word.seen_1.store(s1 | bit, std::memory_order_release);
                                        }
                                    }
                                    if ((word.sticky_unarmed_ro.load(std::memory_order_relaxed) &
                                         bit) != 0) {
                                        word.sticky_unarmed_ro.fetch_and(~bit,
                                                                         std::memory_order_release);
                                    }
                                    if ((ro & bit) != 0) {
                                        word.host_ro.store(ro & ~bit, std::memory_order_release);
                                    }
                                }
                            } else if (l1 < ARMED_L1_COUNT) {
                                if (FastmemRoL2* const l2 =
                                        fastmem_ro_l1[l1].load(std::memory_order_relaxed)) {
                                    const size_t w = static_cast<size_t>((page >> 6) & 1023);
                                    const u64 bit = u64{1} << (page & 63);
                                    auto& word = l2->words[w];
                                    if ((word.sticky_unarmed_ro.load(std::memory_order_relaxed) &
                                         bit) != 0) {
                                        word.sticky_unarmed_ro.fetch_and(~bit,
                                                                         std::memory_order_release);
                                    }
                                    const u64 ro = word.host_ro.load(std::memory_order_relaxed);
                                    if ((ro & bit) != 0) {
                                        word.host_ro.store(ro & ~bit, std::memory_order_release);
                                    }
                                }
                            }
                            if (keep_sticky_ro) {
                                flush_rw_run();
                            } else {
                                if (run_pages == 0) {
                                    run_begin = page;
                                }
                                ++run_pages;
                            }
                        }
                        flush_rw_run();
                    }
                } else {
                    ClearFastmemRoRangeLocked(vaddr, size, false);
                    host_buffer->Protect(vaddr, size, Common::MemoryPermission::ReadWrite);
                }
                if (read_trap_lock.owns_lock()) {
                    ClearArmedReadTrapsLocked(first_page, page_end);
                }
                update_page_table_entries();
            }
        } else {
            update_page_table_entries();
        }
    }

    /// Read traps replace reactive flushing's blanket read protection of every cached page: only
    /// pages the GPU writes are protected, and each one only until its first read
    /// (EDEN_NX2_READ_TRAPS=0 turns them off). Under NCE every fault is taken as a write, so they
    /// are not used there.
    bool ReadTrapsEnabled() const {
        if (env_read_traps_disabled || !current_page_table->fastmem_arena) {
            return false;
        }
        const bool blanket_reactive =
            !cached_use_selective &&
            (Settings::values.use_reactive_flushing.GetValue() ||
             Settings::values.force_reactive_flushing);
        return !blanket_reactive &&
#ifdef HAS_NCE
               !Settings::IsNceEnabled();
#else
               Settings::values.cpu_backend.GetValue() != Settings::CpuBackend::Nce;
#endif
    }

    static constexpr size_t ARMED_L1_SHIFT = 16; // 65,536 pages = 256 MiB per L2 block
    static constexpr size_t ARMED_L1_COUNT = 2048; // 512 GiB (covers 39-bit Switch VA space)
    struct ArmedL2 {
        std::array<std::atomic<u64>, 1024> words{};
    };
    struct FastmemRoL2 {
        struct Word {
            std::atomic<u64> sticky_unarmed_ro{}; // Invariant: subset of (host_ro & seen_1 & ~armed)
            std::atomic<u64> host_ro{};
            std::atomic<u64> seen_0{};
            std::atomic<u64> seen_1{};
        };
        std::array<Word, 1024> words{};
    };

    FastmemRoL2* GetOrAllocFastmemRoL2(size_t l1) {
        if (FastmemRoL2* l2 = fastmem_ro_l1[l1].load(std::memory_order_acquire)) {
            return l2;
        }
        std::scoped_lock lk{fastmem_ro_alloc_mutex};
        if (FastmemRoL2* l2 = fastmem_ro_l1[l1].load(std::memory_order_relaxed)) {
            return l2;
        }
        fastmem_ro_l2_storage.push_back(std::make_unique<FastmemRoL2>());
        FastmemRoL2* l2 = fastmem_ro_l2_storage.back().get();
        fastmem_ro_l1[l1].store(l2, std::memory_order_release);
        return l2;
    }

    void ClearFastmemRoRangeLocked(u64 vaddr, u64 size, bool clear_seen) {
        if (size == 0) {
            return;
        }
        u64 page = vaddr >> LICHII_PAGEBITS;
        const u64 page_end = ((vaddr + size - 1) >> LICHII_PAGEBITS) + 1;
        while (page < page_end) {
            const size_t l1 = static_cast<size_t>(page >> ARMED_L1_SHIFT);
            if (l1 >= ARMED_L1_COUNT) [[unlikely]] {
                break;
            }
            FastmemRoL2* const l2 = fastmem_ro_l1[l1].load(std::memory_order_relaxed);
            if (!l2) {
                page = (static_cast<u64>(l1) + 1) << ARMED_L1_SHIFT;
                continue;
            }
            const size_t w = static_cast<size_t>((page >> 6) & 1023);
            const u64 bit_start = page & 63;
            const u64 bit_count = (std::min<u64>)(64 - bit_start, page_end - page);
            const u64 mask =
                bit_count == 64 ? ~u64{0} : (((u64{1} << bit_count) - 1) << bit_start);
            auto& word = l2->words[w];
            if ((word.sticky_unarmed_ro.load(std::memory_order_relaxed) & mask) != 0) {
                word.sticky_unarmed_ro.fetch_and(~mask, std::memory_order_release);
            }
            const u64 cur_ro = word.host_ro.load(std::memory_order_relaxed);
            if ((cur_ro & mask) != 0) {
                word.host_ro.store(cur_ro & ~mask, std::memory_order_release);
            }
            if (clear_seen) {
                const u64 s0 = word.seen_0.load(std::memory_order_relaxed);
                if ((s0 & mask) != 0) {
                    word.seen_0.store(s0 & ~mask, std::memory_order_relaxed);
                }
                const u64 s1 = word.seen_1.load(std::memory_order_relaxed);
                if ((s1 & mask) != 0) {
                    word.seen_1.store(s1 & ~mask, std::memory_order_release);
                }
            }
            page += bit_count;
        }
    }

    void SetHostRoRangeLocked(u64 first_page, u64 page_end) {
        const bool any_armed = armed_read_trap_count.load(std::memory_order_acquire) != 0;
        u64 page = first_page;
        while (page < page_end) {
            const size_t l1 = static_cast<size_t>(page >> ARMED_L1_SHIFT);
            if (l1 >= ARMED_L1_COUNT) [[unlikely]] {
                break;
            }
            FastmemRoL2* const l2 = GetOrAllocFastmemRoL2(l1);
            const ArmedL2* const armed_l2 =
                any_armed ? armed_l1[l1].load(std::memory_order_acquire) : nullptr;
            const size_t w = static_cast<size_t>((page >> 6) & 1023);
            const u64 bit_start = page & 63;
            const u64 bit_count = (std::min<u64>)(64 - bit_start, page_end - page);
            const u64 mask =
                bit_count == 64 ? ~u64{0} : (((u64{1} << bit_count) - 1) << bit_start);
            auto& word = l2->words[w];
            const u64 cur = word.host_ro.load(std::memory_order_relaxed);
            word.host_ro.store(cur | mask, std::memory_order_release);
            const u64 s1 = word.seen_1.load(std::memory_order_relaxed);
            u64 new_sticky_bits = mask & s1;
            if (new_sticky_bits != 0) {
                if (armed_l2 != nullptr) {
                    new_sticky_bits &= ~armed_l2->words[w].load(std::memory_order_acquire);
                }
                if (new_sticky_bits != 0) {
                    if ((word.sticky_unarmed_ro.load(std::memory_order_relaxed) &
                         new_sticky_bits) != new_sticky_bits) {
                        word.sticky_unarmed_ro.fetch_or(new_sticky_bits, std::memory_order_release);
                    }
                }
            }
            page += bit_count;
        }
    }

    bool IsHostRoSinglePage(u64 page) const noexcept {
        const size_t l1 = static_cast<size_t>(page >> ARMED_L1_SHIFT);
        if (l1 >= ARMED_L1_COUNT) [[unlikely]] {
            return false;
        }
        const FastmemRoL2* const l2 = fastmem_ro_l1[l1].load(std::memory_order_acquire);
        if (!l2) [[unlikely]] {
            return false;
        }
        const size_t w = static_cast<size_t>((page >> 6) & 1023);
        return (l2->words[w].host_ro.load(std::memory_order_acquire) & (u64{1} << (page & 63))) !=
               0;
    }

    bool CanSkipUncacheStickyRoSinglePage(u64 page) const noexcept {
        const size_t l1 = static_cast<size_t>(page >> ARMED_L1_SHIFT);
        if (l1 >= ARMED_L1_COUNT) [[unlikely]] {
            return false;
        }
        const FastmemRoL2* const ro_l2 = fastmem_ro_l1[l1].load(std::memory_order_acquire);
        if (!ro_l2) [[unlikely]] {
            return false;
        }
        const size_t w = static_cast<size_t>((page >> 6) & 1023);
        return (ro_l2->words[w].sticky_unarmed_ro.load(std::memory_order_acquire) &
                (u64{1} << (page & 63))) != 0;
    }

    bool AllHostRoLockFree(u64 first_page, u64 page_end) const noexcept {
        u64 page = first_page;
        while (page < page_end) {
            const size_t l1 = static_cast<size_t>(page >> ARMED_L1_SHIFT);
            if (l1 >= ARMED_L1_COUNT) [[unlikely]] {
                return false;
            }
            const FastmemRoL2* const l2 = fastmem_ro_l1[l1].load(std::memory_order_acquire);
            if (!l2) {
                return false;
            }
            const size_t w = static_cast<size_t>((page >> 6) & 1023);
            const u64 bit_start = page & 63;
            const u64 bit_count = (std::min<u64>)(64 - bit_start, page_end - page);
            const u64 mask =
                bit_count == 64 ? ~u64{0} : (((u64{1} << bit_count) - 1) << bit_start);
            if ((l2->words[w].host_ro.load(std::memory_order_acquire) & mask) != mask) {
                return false;
            }
            page += bit_count;
        }
        return true;
    }

    bool AllStickyUnarmedRoLockFree(u64 first_page, u64 page_end) const noexcept {
        u64 page = first_page;
        while (page < page_end) {
            const size_t l1 = static_cast<size_t>(page >> ARMED_L1_SHIFT);
            if (l1 >= ARMED_L1_COUNT) [[unlikely]] {
                return false;
            }
            const FastmemRoL2* const l2 = fastmem_ro_l1[l1].load(std::memory_order_acquire);
            if (!l2) {
                return false;
            }
            const size_t w = static_cast<size_t>((page >> 6) & 1023);
            const u64 bit_start = page & 63;
            const u64 bit_count = (std::min<u64>)(64 - bit_start, page_end - page);
            const u64 mask =
                bit_count == 64 ? ~u64{0} : (((u64{1} << bit_count) - 1) << bit_start);
            if ((l2->words[w].sticky_unarmed_ro.load(std::memory_order_acquire) & mask) != mask) {
                return false;
            }
            page += bit_count;
        }
        return true;
    }

    bool IsPageArmedLockFree(u64 page) const noexcept {
        if (armed_read_trap_count.load(std::memory_order_acquire) == 0) {
            return false;
        }
        const size_t l1 = static_cast<size_t>(page >> ARMED_L1_SHIFT);
        if (l1 >= ARMED_L1_COUNT) [[unlikely]] {
            return armed_overflow_count.load(std::memory_order_acquire) != 0;
        }
        const ArmedL2* const l2 = armed_l1[l1].load(std::memory_order_acquire);
        if (!l2) {
            return false;
        }
        const size_t w = static_cast<size_t>((page >> 6) & 1023);
        return (l2->words[w].load(std::memory_order_acquire) & (u64{1} << (page & 63))) != 0;
    }

    void RasterizerArmReadTraps(u64 vaddr, u64 size) {
        // Clean cached read areas also need invalidation when reactive flushing is enabled.
        read_trap_generation.fetch_add(1, std::memory_order_release);
#ifdef HAS_NATIVE_PAGE_PROTECTION
        if (nce_pages && vaddr != 0 && size != 0 &&
            AddressSpaceContains(*current_page_table, vaddr, size)) {
            std::scoped_lock lock{nce_page_mutex};
            const u64 begin = vaddr & ~LICHII_PAGEMASK;
            const u64 end = Common::AlignUp(vaddr + size, LICHII_PAGESIZE);
            UpdateNceProtection(begin, end - begin, [](u32 state) {
                if ((state & NceCached) == 0) {
                    return state;
                }
                return (state & ~NceReadReady) + NceCacheGeneration;
            });
            return;
        }
#endif
        if (vaddr == 0 || size == 0 || !AddressSpaceContains(*current_page_table, vaddr, size) ||
            !ReadTrapsEnabled()) {
            return;
        }
        const u64 first_page = vaddr >> LICHII_PAGEBITS;
        const u64 page_end = ((vaddr + size - 1) >> LICHII_PAGEBITS) + 1;
        std::scoped_lock lk{read_trap_mutex};
        std::scoped_lock flk{fastmem_protect_mutex};
        // Before the first entry is read: see the lock-free uncache in RasterizerMarkRegionCached.
        const ReadTrapSequence::Arming arming{read_trap_sequence};
        u64 run_begin = 0;
        u64 run_pages = 0;
        const auto protect_run = [&] {
            if (run_pages > 0) {
                // Reads that hit a cached read area must not skip the flush of a new trap.
                read_trap_generation.fetch_add(1, std::memory_order_release);
                ClearFastmemRoRangeLocked(run_begin << LICHII_PAGEBITS,
                                          run_pages << LICHII_PAGEBITS, false);
                host_buffer->Protect(run_begin << LICHII_PAGEBITS, run_pages << LICHII_PAGEBITS,
                                     Common::MemoryPermission{});
                run_pages = 0;
            }
        };
        for (u64 page = first_page; page != page_end; ++page) {
            const bool cached = std::as_const(current_page_table->entries)[page].Type() ==
                                Common::PageType::RasterizerCachedMemory;
            if (!cached) {
                protect_run();
                continue;
            }
            bool newly_armed = false;
            const size_t l1 = static_cast<size_t>(page >> ARMED_L1_SHIFT);
            if (l1 < ARMED_L1_COUNT) [[likely]] {
                ArmedL2* const l2 = GetOrAllocArmedL2(l1);
                const size_t word_idx = static_cast<size_t>((page >> 6) & 1023);
                const u64 bit = u64{1} << (page & 63);
                if ((l2->words[word_idx].load(std::memory_order_relaxed) & bit) == 0) {
                    l2->words[word_idx].fetch_or(bit, std::memory_order_release);
                    if (FastmemRoL2* const ro_l2 =
                            fastmem_ro_l1[l1].load(std::memory_order_acquire)) {
                        if ((ro_l2->words[word_idx].sticky_unarmed_ro.load(
                                 std::memory_order_relaxed) &
                             bit) != 0) {
                            ro_l2->words[word_idx].sticky_unarmed_ro.fetch_and(
                                ~bit, std::memory_order_release);
                        }
                    }
                    newly_armed = true;
                }
            } else {
                if (armed_read_traps_overflow.insert(page).second) {
                    armed_overflow_count.fetch_add(1, std::memory_order_release);
                    newly_armed = true;
                }
            }
            if (!newly_armed) {
                protect_run();
                continue;
            }
            armed_read_trap_count.fetch_add(1, std::memory_order_release);
            if (run_pages == 0) {
                run_begin = page;
            }
            ++run_pages;
        }
        protect_run();
    }

    ArmedL2* GetOrAllocArmedL2(size_t l1) {
        ArmedL2* l2 = armed_l1[l1].load(std::memory_order_relaxed);
        if (!l2) {
            armed_l2_storage.push_back(std::make_unique<ArmedL2>());
            l2 = armed_l2_storage.back().get();
            armed_l1[l1].store(l2, std::memory_order_release);
        }
        return l2;
    }

    bool AnyArmedInRangeLockFree(u64 first_page, u64 page_end) const noexcept {
        if (armed_read_trap_count.load(std::memory_order_acquire) == 0) {
            return false;
        }
        if (first_page + 1 == page_end) [[likely]] {
            const size_t l1 = static_cast<size_t>(first_page >> ARMED_L1_SHIFT);
            if (l1 >= ARMED_L1_COUNT) [[unlikely]] {
                return armed_overflow_count.load(std::memory_order_acquire) != 0;
            }
            const ArmedL2* const l2 = armed_l1[l1].load(std::memory_order_acquire);
            if (!l2) {
                return false;
            }
            const size_t word_idx = static_cast<size_t>((first_page >> 6) & 1023);
            return (l2->words[word_idx].load(std::memory_order_acquire) &
                    (u64{1} << (first_page & 63))) != 0;
        }
        u64 page = first_page;
        while (page < page_end) {
            const size_t l1 = static_cast<size_t>(page >> ARMED_L1_SHIFT);
            if (l1 >= ARMED_L1_COUNT) [[unlikely]] {
                return armed_overflow_count.load(std::memory_order_acquire) != 0;
            }
            const ArmedL2* const l2 = armed_l1[l1].load(std::memory_order_acquire);
            if (!l2) {
                page = (static_cast<u64>(l1) + 1) << ARMED_L1_SHIFT;
                continue;
            }
            const size_t word_idx = static_cast<size_t>((page >> 6) & 1023);
            const u64 bit_start = page & 63;
            const u64 bit_count = (std::min<u64>)(64 - bit_start, page_end - page);
            const u64 mask =
                bit_count == 64 ? ~u64{0} : (((u64{1} << bit_count) - 1) << bit_start);
            if ((l2->words[word_idx].load(std::memory_order_acquire) & mask) != 0) {
                return true;
            }
            page += bit_count;
        }
        return false;
    }

    bool ReadTrapArmed(u64 vaddr, u64 size) {
        if (armed_read_trap_count.load(std::memory_order_relaxed) == 0) {
            return false;
        }
        const u64 first_page = vaddr >> LICHII_PAGEBITS;
        const u64 page_end = ((vaddr + (std::max<u64>)(size, 1) - 1) >> LICHII_PAGEBITS) + 1;
        if (!AnyArmedInRangeLockFree(first_page, page_end)) {
            return false;
        }
        if (((page_end - 1) >> ARMED_L1_SHIFT) < ARMED_L1_COUNT) [[likely]] {
            return true;
        }
        std::scoped_lock lk{read_trap_mutex};
        const auto it = armed_read_traps_overflow.lower_bound(first_page);
        return it != armed_read_traps_overflow.end() && *it < page_end;
    }

    /// Takes read permission away again from armed pages that were just cached again.
    void ProtectArmedPages(u64 vaddr, u64 size) {
        if (size == 0 || armed_read_trap_count.load(std::memory_order_relaxed) == 0) {
            return;
        }
        const u64 first_page = vaddr >> LICHII_PAGEBITS;
        const u64 page_end = ((vaddr + size - 1) >> LICHII_PAGEBITS) + 1;
        if (!AnyArmedInRangeLockFree(first_page, page_end)) {
            return;
        }
        std::scoped_lock lk{read_trap_mutex};
        std::scoped_lock flk{fastmem_protect_mutex};
        u64 run_begin = 0;
        u64 run_pages = 0;
        const auto flush_run = [&] {
            if (run_pages > 0) {
                ClearFastmemRoRangeLocked(run_begin << LICHII_PAGEBITS,
                                          run_pages << LICHII_PAGEBITS, false);
                host_buffer->Protect(run_begin << LICHII_PAGEBITS, run_pages << LICHII_PAGEBITS,
                                     Common::MemoryPermission{});
                run_pages = 0;
            }
        };
        u64 page = first_page;
        while (page < page_end) {
            const size_t l1 = static_cast<size_t>(page >> ARMED_L1_SHIFT);
            if (l1 >= ARMED_L1_COUNT) [[unlikely]] {
                flush_run();
                for (auto it = armed_read_traps_overflow.lower_bound(page);
                     it != armed_read_traps_overflow.end() && *it < page_end; ++it) {
                    ClearFastmemRoRangeLocked(*it << LICHII_PAGEBITS, LICHII_PAGESIZE, false);
                    host_buffer->Protect(*it << LICHII_PAGEBITS, LICHII_PAGESIZE,
                                         Common::MemoryPermission{});
                }
                break;
            }
            const ArmedL2* const l2 = armed_l1[l1].load(std::memory_order_relaxed);
            if (!l2) {
                flush_run();
                page = (static_cast<u64>(l1) + 1) << ARMED_L1_SHIFT;
                continue;
            }
            const size_t word_idx = static_cast<size_t>((page >> 6) & 1023);
            const u64 bit_start = page & 63;
            const u64 bit_count = (std::min<u64>)(64 - bit_start, page_end - page);
            const u64 mask =
                bit_count == 64 ? ~u64{0} : (((u64{1} << bit_count) - 1) << bit_start);
            const u64 word = l2->words[word_idx].load(std::memory_order_relaxed) & mask;
            if (word == 0) {
                flush_run();
            } else if (word == mask) {
                if (run_pages == 0) {
                    run_begin = page;
                }
                run_pages += bit_count;
            } else {
                for (u64 b = 0; b < bit_count; ++b) {
                    if ((word >> (bit_start + b)) & 1) {
                        if (run_pages == 0) {
                            run_begin = page + b;
                        }
                        ++run_pages;
                    } else {
                        flush_run();
                    }
                }
            }
            page += bit_count;
        }
        flush_run();
    }

    /// Clears armed read-trap bits for [first_page, page_end) without changing host protections.
    /// Caller must hold read_trap_mutex (and fastmem_protect_mutex).
    void ClearArmedReadTrapsLocked(u64 first_page, u64 page_end) {
        if (armed_read_trap_count.load(std::memory_order_relaxed) == 0) {
            return;
        }
        u64 page = first_page;
        while (page < page_end) {
            const size_t l1 = static_cast<size_t>(page >> ARMED_L1_SHIFT);
            if (l1 >= ARMED_L1_COUNT) [[unlikely]] {
                auto it = armed_read_traps_overflow.lower_bound(page);
                while (it != armed_read_traps_overflow.end() && *it < page_end) {
                    it = armed_read_traps_overflow.erase(it);
                    armed_overflow_count.fetch_sub(1, std::memory_order_release);
                    armed_read_trap_count.fetch_sub(1, std::memory_order_release);
                }
                break;
            }
            ArmedL2* const l2 = armed_l1[l1].load(std::memory_order_relaxed);
            if (!l2) {
                page = (static_cast<u64>(l1) + 1) << ARMED_L1_SHIFT;
                continue;
            }
            const size_t word_idx = static_cast<size_t>((page >> 6) & 1023);
            const u64 bit_start = page & 63;
            const u64 bit_count = (std::min<u64>)(64 - bit_start, page_end - page);
            const u64 mask =
                bit_count == 64 ? ~u64{0} : (((u64{1} << bit_count) - 1) << bit_start);
            const u64 word = l2->words[word_idx].load(std::memory_order_relaxed) & mask;
            if (word != 0) {
                l2->words[word_idx].fetch_and(~word, std::memory_order_release);
                armed_read_trap_count.fetch_sub(static_cast<size_t>(std::popcount(word)),
                                                std::memory_order_release);
            }
            page += bit_count;
        }
    }

    /// A slow-path read of a cached page: its trap, if any, has done its job. Returns whether a
    /// page was armed (t_read_trap_disarmed).
    bool DisarmReadTraps(u64 vaddr, size_t size) {
        if (size == 0 || armed_read_trap_count.load(std::memory_order_relaxed) == 0) {
            return false;
        }
        const u64 first_page = vaddr >> LICHII_PAGEBITS;
        const u64 page_end = ((vaddr + size - 1) >> LICHII_PAGEBITS) + 1;
        if (!AnyArmedInRangeLockFree(first_page, page_end)) {
            return false;
        }
        std::scoped_lock lk{read_trap_mutex};
        std::scoped_lock flk{fastmem_protect_mutex};
        bool disarmed = false;
        u64 run_begin = 0;
        u64 run_pages = 0;
        const auto flush_run = [&] {
            if (run_pages > 0) {
                ClearFastmemRoRangeLocked(run_begin << LICHII_PAGEBITS,
                                          run_pages << LICHII_PAGEBITS, false);
                host_buffer->Protect(run_begin << LICHII_PAGEBITS, run_pages << LICHII_PAGEBITS,
                                     Common::MemoryPermission::Read);
                run_pages = 0;
            }
        };
        u64 page = first_page;
        while (page < page_end) {
            const size_t l1 = static_cast<size_t>(page >> ARMED_L1_SHIFT);
            if (l1 >= ARMED_L1_COUNT) [[unlikely]] {
                flush_run();
                auto it = armed_read_traps_overflow.lower_bound(page);
                while (it != armed_read_traps_overflow.end() && *it < page_end) {
                    ClearFastmemRoRangeLocked(*it << LICHII_PAGEBITS, LICHII_PAGESIZE, false);
                    host_buffer->Protect(*it << LICHII_PAGEBITS, LICHII_PAGESIZE,
                                         Common::MemoryPermission::Read);
                    it = armed_read_traps_overflow.erase(it);
                    disarmed = true;
                    armed_overflow_count.fetch_sub(1, std::memory_order_release);
                    armed_read_trap_count.fetch_sub(1, std::memory_order_release);
                }
                break;
            }
            ArmedL2* const l2 = armed_l1[l1].load(std::memory_order_relaxed);
            if (!l2) {
                flush_run();
                page = (static_cast<u64>(l1) + 1) << ARMED_L1_SHIFT;
                continue;
            }
            const size_t word_idx = static_cast<size_t>((page >> 6) & 1023);
            const u64 bit_start = page & 63;
            const u64 bit_count = (std::min<u64>)(64 - bit_start, page_end - page);
            const u64 mask =
                bit_count == 64 ? ~u64{0} : (((u64{1} << bit_count) - 1) << bit_start);
            const u64 word = l2->words[word_idx].load(std::memory_order_relaxed) & mask;
            if (word == 0) {
                flush_run();
            } else {
                disarmed = true;
                l2->words[word_idx].fetch_and(~word, std::memory_order_release);
                armed_read_trap_count.fetch_sub(static_cast<size_t>(std::popcount(word)),
                                                std::memory_order_release);
                if (word == mask) {
                    if (run_pages == 0) {
                        run_begin = page;
                    }
                    run_pages += bit_count;
                } else {
                    for (u64 b = 0; b < bit_count; ++b) {
                        if ((word >> (bit_start + b)) & 1) {
                            if (run_pages == 0) {
                                run_begin = page + b;
                            }
                            ++run_pages;
                        } else {
                            flush_run();
                        }
                    }
                }
            }
            page += bit_count;
        }
        flush_run();
        return disarmed;
    }

    /**
     * Maps a region of pages as a specific type.
     *
     * @param page_table The page table to use to perform the mapping.
     * @param base       The base address to begin mapping at.
     * @param size       The total size of the range in bytes.
     * @param target     The target address to begin mapping from.
     * @param type       The page type to map the memory as.
     */
    void MapPages(Common::PageTable& page_table, Common::ProcessAddress base_address, u64 size,
                  Common::PhysicalAddress target, Common::PageType type) {
        auto base = GetInteger(base_address);

        LOG_DEBUG(HW_Memory, "Mapping {:016X} onto {:016X}-{:016X}", GetInteger(target),
                  base * LICHII_PAGESIZE, (base + size) * LICHII_PAGESIZE);

        const auto end = base + size;
        ASSERT_MSG(end <= page_table.entries.size(), "out of range mapping at {:016X}", base + page_table.entries.size());

        if (!target) {
            ASSERT_MSG(type != Common::PageType::Memory,
                       "Mapping memory page without a pointer @ {:016x}", base * LICHII_PAGESIZE);

            page_table.entries.ZeroRegion(base, end);
        } else {
            u64 mapping_id = block_count.load(std::memory_order_relaxed);
            constexpr u64 exhausted_count =
                u64{Common::PageTable::PageEntryData::INVALID_BLOCK_ID} + 1;
            while (mapping_id < exhausted_count &&
                   !block_count.compare_exchange_weak(mapping_id, mapping_id + 1,
                                                      std::memory_order_relaxed)) {
            }
            const u16 current_block =
                Common::PageTable::PageEntryData::BlockIdForMapping(mapping_id);

            page_table.entries.CommitRegion(base, end);
            while (base != end) {
                auto host_ptr = reinterpret_cast<u64>(system.DeviceMemory().GetPointer<u8>(target)) - (base << LICHII_PAGEBITS);;
                auto& entry = page_table.entries.GetUnchecked(base);

                entry.Store(false, type, current_block, host_ptr);
                ASSERT_MSG(page_table.entries[base].Pointer(),
                           "memory mapping base yield a nullptr within the table");

                base += 1;
                target += LICHII_PAGESIZE;
            }
        }
    }

    template<typename F, typename G>
    [[nodiscard]] u8* GetPointerImpl(u64 vaddr, F&& on_unmapped, G&& on_rasterizer) const {
        // AARCH64 masks the upper 16 bit of all memory accesses
        vaddr &= 0xffffffffffffULL;
        if (AddressSpaceContains(*current_page_table, vaddr, 1)) [[likely]] {
            // Avoid adding any extra logic to this fast-path block
            const auto raw = current_page_table->entries[vaddr >> LICHII_PAGEBITS].Raw();
            if (auto pointer = Common::PageTable::PageEntryData::ExtractPointer(raw); pointer) [[likely]] {
                return reinterpret_cast<u8*>(pointer + vaddr);
            } else {
                switch (static_cast<Common::PageType>(raw.type)) {
                case Common::PageType::Memory:
                    ASSERT_MSG(false, "Mapped memory page without a pointer @ {:#016x}", vaddr);
                    return nullptr;
                case Common::PageType::DebugMemory: {
                    const uintptr_t paddr = Common::PageTable::PageEntryData::ExtractPointer(
                        raw, /*ignore_marked=*/true);
                    return paddr ? reinterpret_cast<u8*>(paddr + vaddr) : nullptr;
                }
                case Common::PageType::RasterizerCachedMemory: {
                    const uintptr_t paddr = Common::PageTable::PageEntryData::ExtractPointer(
                        raw, /*ignore_marked=*/true);
                    u8* const host_ptr = paddr ? reinterpret_cast<u8*>(paddr + vaddr) : nullptr;
                    if constexpr (std::is_invocable_v<G, u8*>) {
                        on_rasterizer(host_ptr);
                    } else {
                        on_rasterizer();
                    }
                    return host_ptr;
                }
                case Common::PageType::Unmapped: [[unlikely]] {
                    on_unmapped();
                    return nullptr;
                }
                default:
                    UNREACHABLE();
                }
                return nullptr;
            }
        } else {
            on_unmapped();
            return nullptr;
        }
    }

    [[nodiscard]] u8* GetPointer(const Common::ProcessAddress vaddr) const {
        return GetPointerImpl(
            GetInteger(vaddr),
            [vaddr]() {
                LOG_ERROR(HW_Memory, "Unmapped GetPointer @ {:#016x}", GetInteger(vaddr));
            },
            []() {});
    }

    [[nodiscard]] u8* GetPointerSilent(const Common::ProcessAddress vaddr) const {
        return GetPointerImpl(
            GetInteger(vaddr), []() {}, []() {});
    }

    /// @brief Reads a particular data type out of memory at the given virtual address.
    /// @param vaddr The virtual address to read the data type from.
    /// @tparam T The data type to read out of memory.
    /// @returns The instance of T read from the specified virtual address.
    template <typename T>
    inline T Read(Common::ProcessAddress vaddr) noexcept requires(std::is_trivially_copyable_v<T>) {
        const u64 addr = GetInteger(vaddr);
        if (auto const ptr = GetPointerImpl(addr, [addr]() {
            // A guest spinning on a bad pointer reads unmapped memory tens of thousands of times
            // a second: keep the first ones and then a sample.
            static std::atomic<u64> unmapped_reads{};
            if (const u64 count = unmapped_reads.fetch_add(1); count < 1000 || count % 100000 == 0) {
                LOG_ERROR(HW_Memory, "Unmapped Read{} @ {:#016x} (#{})", sizeof(T) * 8, addr, count);
            }
            ++UnmappedReadFlag();
        }, [&]() {
            if (!ReadTrapsEnabled() || ReadTrapArmed(addr & 0xffffffffffffULL, sizeof(T))) {
                HandleRasterizerDownload(addr, sizeof(T));
            }
        }); ptr) [[likely]] {
            // It may be tempting to rewrite this particular section to use "reinterpret_cast";
            // afterall, it's trivially copyable so surely it can be copied ov- Alignment.
            // Remember, alignment. memcpy() will deal with all the alignment extremely fast.
            T result{};
            std::memcpy(&result, ptr, sizeof(T));
            return result;
        }
        return T{};
    }

    /// @brief Writes a particular data type to memory at the given virtual address.
    /// @param vaddr The virtual address to write the data type to.
    /// @tparam T The data type to write to memory.
    template <typename T>
    inline void Write(Common::ProcessAddress vaddr, const T data) noexcept requires(std::is_trivially_copyable_v<T>) {
        const u64 addr = GetInteger(vaddr);
        bool rasterizer_write = false;
        u64 generation = 0;
        if (auto const ptr = GetPointerImpl(addr, [addr, data]() {
            // As with unmapped reads, a guest spinning on a bad pointer writes unmapped memory
            // tens of thousands of times a second (#1340's fill loop): keep the first ones and
            // then a sample.
            static std::atomic<u64> unmapped_writes{};
            if (const u64 count = unmapped_writes.fetch_add(1); count < 1000 || count % 100000 == 0) {
                LOG_ERROR(HW_Memory, "Unmapped Write{} @ {:#016x} = {:#016x}", sizeof(T) * 8, addr, u64(data));
            }
        }, [&](u8* host_ptr) {
            generation = TrackedGeneration(addr, sizeof(T));
            HandleRasterizerWrite(addr, sizeof(T), host_ptr);
            rasterizer_write = true;
        }); ptr) [[likely]] {
            std::memcpy(ptr, &data, sizeof(T));
            if (rasterizer_write) [[unlikely]] {
                NoteStoredWrite(addr, sizeof(T), generation);
                VideoCommon::GpuTrace::NoteCpuWrite(ptr, sizeof(T));
            }
        }
        if (rasterizer_write) [[unlikely]] {
            EndRasterizerWrite();
        }
    }

    template <typename T>
    bool WriteExclusive(Common::ProcessAddress vaddr, const T data, const T expected) {
        bool rasterizer_write = false;
        u64 generation = 0;
        u8* const ptr = GetPointerImpl(
            GetInteger(vaddr),
            [vaddr, data]() {
                LOG_ERROR(HW_Memory, "Unmapped WriteExclusive{} @ {:#016x} = {:#016x}",
                          sizeof(T) * 8, GetInteger(vaddr), static_cast<u64>(data));
            },
            [&](u8* host_ptr) {
                generation = TrackedGeneration(GetInteger(vaddr), sizeof(T));
                HandleRasterizerWrite(GetInteger(vaddr), sizeof(T), host_ptr);
                rasterizer_write = true;
            });
        SCOPE_EXIT {
            if (rasterizer_write) {
                EndRasterizerWrite();
            }
        };
        if (ptr) {
            const bool stored = Common::AtomicCompareAndSwap(reinterpret_cast<T*>(ptr), data, expected);
            if (stored && rasterizer_write) {
                NoteStoredWrite(GetInteger(vaddr), sizeof(T), generation);
            }
            VideoCommon::GpuTrace::NoteCpuWrite(ptr, sizeof(T));
            return stored;
        }
        return true;
    }

    bool WriteExclusive128(Common::ProcessAddress vaddr, const u128 data, const u128 expected) {
        bool rasterizer_write = false;
        u64 generation = 0;
        u8* const ptr = GetPointerImpl(
            GetInteger(vaddr),
            [vaddr, data]() {
                LOG_ERROR(HW_Memory, "Unmapped WriteExclusive128 @ {:#016x} = {:#016x}{:016X}",
                          GetInteger(vaddr), static_cast<u64>(data[1]), static_cast<u64>(data[0]));
            },
            [&](u8* host_ptr) {
                generation = TrackedGeneration(GetInteger(vaddr), sizeof(u128));
                HandleRasterizerWrite(GetInteger(vaddr), sizeof(u128), host_ptr);
                rasterizer_write = true;
            });
        SCOPE_EXIT {
            if (rasterizer_write) {
                EndRasterizerWrite();
            }
        };
        if (ptr) {
            const bool stored = Common::AtomicCompareAndSwap(reinterpret_cast<u64*>(ptr), data, expected);
            if (stored && rasterizer_write) {
                NoteStoredWrite(GetInteger(vaddr), sizeof(u128), generation);
            }
            VideoCommon::GpuTrace::NoteCpuWrite(ptr, sizeof(u128));
            return stored;
        }
        return true;
    }

    /// A rasterizer-cached page whose host pointer is outside the emulated physical memory has no
    /// device address to flush or invalidate (its lookup used to read far out of bounds).
    void ReportForeignPointer(VAddr v_address, const u8* p) const {
        static std::atomic<u32> reported{};
        if (reported.fetch_add(1, std::memory_order_relaxed) >= 16) {
            return;
        }
        const auto raw =
            current_page_table->entries[(v_address & 0xffffffffffffULL) >> LICHII_PAGEBITS].Raw();
        LOG_ERROR(HW_Memory,
                  "Rasterizer access at {:#x}: host pointer {} is outside the emulated physical "
                  "memory at {} (page type {}, block {})",
                  v_address, fmt::ptr(p),
                  fmt::ptr(system.DeviceMemory().buffer.BackingBasePointer()),
                  static_cast<u32>(raw.type), static_cast<u32>(raw.block));
    }

    void HandleRasterizerDownload(VAddr v_address, size_t size) {
        if (!Kernel::Nx2ThreadStats::g_enabled) {
            DownloadFromRasterizer(v_address, size);
            return;
        }
        auto& timing = system.CoreTiming();
        const u64 start = timing.GetClockTicks();
        const u64 reads = VideoCore::AsyncReadback::t_reads;
        DownloadFromRasterizer(v_address, size);
        Kernel::Nx2ThreadStats::CountMemory(Kernel::Nx2ThreadStats::t_run,
                                            timing.GetClockTicks() - start,
                                            VideoCore::AsyncReadback::t_reads != reads);
    }

    void DownloadFromRasterizer(VAddr v_address, size_t size) {
        const auto* p = GetPointerImpl(
            v_address, []() {}, []() {});
        if (!gpu_device_memory) [[unlikely]] {
            gpu_device_memory = &system.Host1x().MemoryManager();
        }
        if (!gpu_device_memory->IsPhysicalPointer(p)) [[unlikely]] {
            ReportForeignPointer(v_address, p);
            return;
        }
        const size_t core = system.Kernel().GetCurrentHostThreadID();
        if (core >= Core::Hardware::NUM_CPU_CORES) {
            // A service thread has no slot in the arrays below, and it does not use a slot of a
            // core. It keeps no area, so it asks on each read.
            if (static std::atomic_flag logged; !logged.test_and_set(std::memory_order_relaxed)) {
                LOG_INFO(HW_Memory, "Read of cached guest memory from a thread that is not a core");
            }
            Common::ScratchBuffer<u32> scratch;
            gpu_device_memory->ApplyOpOnPointer(p, scratch, [&](DAddr address) {
                t_read_trap_disarmed = DisarmReadTraps(v_address, size);
                (void)system.GPU().OnCPURead(address, size);
                t_read_trap_disarmed = false;
            });
            return;
        }
        auto& current_area = rasterizer_read_areas[core];
        if (const u64 generation = read_trap_generation.load(std::memory_order_acquire);
            read_area_generations[core] != generation) {
            current_area = {};
            read_area_generations[core] = generation;
        }
        gpu_device_memory->ApplyOpOnPointer(p, scratch_buffers[core], [&](DAddr address) {
            const DAddr end_address = address + size;
            if (current_area.start_address <= address && end_address <= current_area.end_address)
                [[likely]] {
                return;
            }
            t_read_trap_disarmed = DisarmReadTraps(v_address, size);
            current_area = system.GPU().OnCPURead(address, size);
            t_read_trap_disarmed = false;
        });
    }

    /// Read before a write marks its pages (HandleRasterizerWrite), for NoteStoredWrite.
    [[nodiscard]] static u64 TrackedGeneration(u64 vaddr, size_t size) noexcept {
        if (size == 0) [[unlikely]] {
            return 0;
        }
        const u64 clean = vaddr & 0xffffffffffffULL;
        const u64 end_minus_one = clean + size - 1;
        constexpr size_t bucket_shift = LICHII_PAGEBITS + Core::TRACKED_GEN_VPAGE_SHIFT;
        if (end_minus_one >= clean && (clean >> bucket_shift) == (end_minus_one >> bucket_shift))
            [[likely]] {
            const size_t stripe = Core::TrackedGenerationStripeForVAddr(clean);
            const u64 gen =
                Core::g_pages_tracked_generations[stripe].gen.load(std::memory_order_relaxed);
            return gen;
        }
        return Core::TRACKED_GEN_MULTI_STRIPE_SENTINEL;
    }

    /// After a write that marked its pages stored its bytes. The mark comes first, so a cache
    /// tracking a page again in between (BufferCache::SynchronizeBuffer, a texture upload) read
    /// the page as clean and could take the old bytes: the stored ones then never reached it,
    /// until the page was written again. The gap is wide: the mark gives the buffer cache's lock
    /// up before the write untracks its pages (system calls, RasterizerVulkan::OnCPUWrite) and
    /// stores, and a binding synchronized at every draw takes the lock back right away. Pages
    /// tracked again since the mark, over a page of the write that is tracked now, mark the write
    /// again.
    void NoteStoredWrite(VAddr v_address, size_t size, u64 generation) {
        if (size == 0) [[unlikely]] {
            return;
        }
        // Pairs with UpdatePagesCachedCount/Batch's seq_cst fetch_add: this store is in the
        // cache's read, or the stripe bump is seen here.
        std::atomic_thread_fence(std::memory_order_seq_cst);
        // The address the store went to: GetPointerImpl drops the upper 16 bits (AArch64 tags).
        v_address &= 0xffffffffffffULL;
        if (generation != Core::TRACKED_GEN_MULTI_STRIPE_SENTINEL) [[likely]] {
            const size_t stripe = Core::TrackedGenerationStripeForVAddr(v_address);
            if (Core::g_pages_tracked_generations[stripe].gen.load(std::memory_order_relaxed) ==
                generation) [[likely]] {
                return;
            }
        }
        if (!AddressSpaceContains(*current_page_table, v_address, size)) {
            return;
        }
        const u64 end_address = v_address + size;
        const u64 first_page = v_address >> LICHII_PAGEBITS;
        const u64 last_page = (end_address - 1) >> LICHII_PAGEBITS;
        bool logged = false;
        for (u64 page = first_page; page <= last_page; ++page) {
            if (current_page_table->entries[page].Type() !=
                Common::PageType::RasterizerCachedMemory) {
                continue;
            }
            if (!logged) {
                logged = true;
                static std::atomic<u64> marked_again{};
                const u64 count = marked_again.fetch_add(1, std::memory_order_relaxed) + 1;
                if (std::has_single_bit(count) && count <= (u64{1} << 20)) {
                    LOG_INFO(HW_Memory,
                             "CPU writes marked again after a cache tracked their pages: {}",
                             count);
                }
            }
            const u64 seg_start = (std::max)(v_address, page << LICHII_PAGEBITS);
            const u64 seg_end = (std::min)(end_address, (page + 1) << LICHII_PAGEBITS);
            HandleRasterizerWrite(seg_start, seg_end - seg_start);
            EndRasterizerWrite();
        }
    }

    /// Callers store the bytes after this and call EndRasterizerWrite once they landed.
    void HandleRasterizerWrite(VAddr v_address, size_t size, const u8* host_ptr = nullptr) {
        VideoCommon::Nx2FastDraw::BeginMemoryChange();
        if (!Kernel::Nx2ThreadStats::g_enabled) {
            WriteToRasterizer(v_address, size, host_ptr);
            return;
        }
        auto& timing = system.CoreTiming();
        const u64 start = timing.GetClockTicks();
        WriteToRasterizer(v_address, size, host_ptr);
        Kernel::Nx2ThreadStats::CountMemory(Kernel::Nx2ThreadStats::t_run,
                                            timing.GetClockTicks() - start, false);
    }

    void EndRasterizerWrite() {
        VideoCommon::Nx2FastDraw::EndMemoryChange();
    }

    void WriteToRasterizer(VAddr v_address, size_t size, const u8* host_ptr = nullptr) {
        const auto* p = host_ptr ? host_ptr : GetPointerImpl(v_address, []() {}, []() {});
        constexpr size_t non_core_slot = Core::Hardware::NUM_CPU_CORES;
        const size_t core = (std::min)(static_cast<size_t>(system.Kernel().GetCurrentHostThreadID()),
                                       non_core_slot); // non-core threads share slot NUM_CPU_CORES.
        if (!gpu_device_memory) [[unlikely]] {
            gpu_device_memory = &system.Host1x().MemoryManager();
        }
        if (!gpu_device_memory->IsPhysicalPointer(p)) [[unlikely]] {
            ReportForeignPointer(v_address, p);
            return;
        }
        // Guard only non-core threads; guest cores 0..NUM_CPU_CORES-1 each own their own slot.
        if (core == non_core_slot) [[unlikely]] {
            sys_core_guard.lock();
        }
        SCOPE_EXIT {
            if (core == non_core_slot) [[unlikely]] {
                sys_core_guard.unlock();
            }
        };
        gpu_device_memory->ApplyOpOnPointer(p, scratch_buffers[core], [&](DAddr address) {
            auto& current_area = rasterizer_write_areas[core];
            PAddr subaddress = address >> LICHII_PAGEBITS;
            // Performance note:
            // It may not be a good idea to assume accesses are within the same subaddress (i.e same page)
            // It is often the case the games like to access wildly different addresses. Hence why I propose
            // we should let the compiler just do it's thing...
            if (current_area.last_address != subaddress) {
                // Short circuit the need to check for address/size
                auto const do_collection = (address != 0 && size != 0)
                    && system.GPU().OnCPUWrite(address, size);
                if (do_collection) {
                    current_area.last_address = subaddress;
                } else {
                    return;
                }
            }
            gpu_dirty_managers[core].Collect(address, size);
            // A download writing to guest memory here may have looked at the collected writes
            // before this one: its bytes would land over the ones stored after this returns.
            VideoCore::DownloadLanding::Await(address, size);
        });
    }

    struct GPUDirtyState {
        PAddr last_address;
    };

    void InvalidateGPUMemory(u8* p, size_t size) {
        // NCE stores the bytes once the trap returns: flagged before they land (pages it
        // untracks are flagged once unwatched).
        VideoCommon::Nx2FastDraw::BeginMemoryChange();
        VideoCommon::Nx2FastDraw::EndMemoryChange();
        constexpr size_t non_core_slot = Core::Hardware::NUM_CPU_CORES;
        const size_t core = (std::min)(static_cast<size_t>(system.Kernel().GetCurrentHostThreadID()),
                                       non_core_slot); // non-core threads share slot NUM_CPU_CORES.
        if (!gpu_device_memory) [[unlikely]] {
            gpu_device_memory = &system.Host1x().MemoryManager();
        }
        // Guard only non-core threads; guest cores 0..NUM_CPU_CORES-1 each own their own slot.
        if (core == non_core_slot) [[unlikely]] {
            sys_core_guard.lock();
        }
        SCOPE_EXIT {
            if (core == non_core_slot) [[unlikely]] {
                sys_core_guard.unlock();
            }
        };
        auto& gpu = system.GPU();
        gpu_device_memory->ApplyOpOnPointer(
            p, scratch_buffers[core], [&](DAddr address) { gpu.InvalidateRegion(address, size, true); });
    }

#ifdef HAS_NATIVE_PAGE_PROTECTION
    static constexpr u32 NceBaseMask = 0x7;
    static constexpr u32 NceCached = 1u << 3;
    static constexpr u32 NceReadReady = 1u << 4;
    static constexpr u32 NceCacheGeneration = 1u << 5;

    static Common::MemoryPermission NceHostPermission(u32 state) {
        const auto base = static_cast<Common::MemoryPermission>(state & NceBaseMask);
        if ((state & NceCached) == 0) {
            return base;
        }
        auto mask = Common::MemoryPermission::Execute;
        if ((state & NceReadReady) != 0) {
            mask |= Common::MemoryPermission::Read;
        }
        return base & mask;
    }

    template <typename Update>
    void UpdateNceProtection(u64 address, u64 size, Update update) {
        const u64 first = address >> LICHII_PAGEBITS;
        const u64 end = first + (size >> LICHII_PAGEBITS);
        u64 run_start = first;
        auto run_permission = Common::MemoryPermission{};
        const auto finish_run = [&](u64 page) {
            if (page > run_start) {
#ifdef HAS_HYPERVISOR
                hv_vm->Protect(run_start << LICHII_PAGEBITS,
                               (page - run_start) << LICHII_PAGEBITS, run_permission);
#else
                host_buffer->Protect(run_start << LICHII_PAGEBITS,
                                     (page - run_start) << LICHII_PAGEBITS, run_permission);
#endif
            }
            run_start = page;
        };
        nce_pages->CommitRegion(first, end);
        for (u64 page = first; page < end; ++page) {
            auto& state = nce_pages->GetUnchecked(page);
            const u32 previous = state;
            state = update(state);
            const auto permission = NceHostPermission(state);
            if (permission == NceHostPermission(previous)) {
                finish_run(page);
                run_start = page + 1;
            } else if (permission != run_permission) {
                finish_run(page);
                run_permission = permission;
            }
        }
        finish_run(end);
    }

    std::optional<u64> RecoverNceAccess(u64 fault_address, bool write,
                                        std::optional<u64> prior_trap, bool* guest_unmapped) {
        const u64 address = fault_address & ~LICHII_PAGEMASK;
        const u64 page = address >> LICHII_PAGEBITS;
        const auto access = write ? Common::MemoryPermission::Write : Common::MemoryPermission::Read;
        if (guest_unmapped) {
            *guest_unmapped = false;
        }
        if (!nce_pages || page >= nce_pages->size()) {
            return std::nullopt;
        }
        std::unique_lock lock{nce_page_mutex};
        const auto state = (*nce_pages)[page];
        const auto base = static_cast<Common::MemoryPermission>(state & NceBaseMask);
        const auto [ptr, type, block] = current_page_table->entries[page].PointerTypeBlock(true);
        if (guest_unmapped) {
            *guest_unmapped = ptr == 0;
        }
        const auto trap_key = [](u16 mapping, u32 page_state) {
            return (static_cast<u64>(mapping) << 32) | (page_state / NceCacheGeneration);
        };
        // A refused fault freezes the guest thread, and the guest's ESR looks the same for a page
        // it never mapped and a stage-1 mapping that went missing, so record what the page held.
        const auto refuse = [&](const char* reason) {
            static std::atomic<u64> refusals{};
            if (const u64 count = refusals.fetch_add(1); count < 32 || count % 1000 == 0) {
                LOG_WARNING(HW_Memory,
                            "Native fault refused ({}): address {:#x}, page pointer {:#x}, type "
                            "{}, base permissions {:#x}, cache state {:#x}, host permissions "
                            "{:#x} (#{})",
                            reason, fault_address, ptr, static_cast<int>(type),
                            static_cast<u32>(base), state,
                            static_cast<u32>(NceHostPermission(state)), count);
            }
            return std::nullopt;
        };
        if (ptr == 0 || !True(base & access) ||
            (type != Common::PageType::Memory && type != Common::PageType::RasterizerCachedMemory)) {
            return refuse("the guest does not map the page for this access");
        }
        if (True(NceHostPermission(state) & access)) {
            const u64 trap = trap_key(block, state);
            return state >= NceCacheGeneration && prior_trap != trap ? std::optional{trap}
                                                                    : refuse("stale trap");
        }
        if (type != Common::PageType::RasterizerCachedMemory) {
            return refuse("the host protection does not follow the guest's permission");
        }
        for (u32 attempt = 0;; ++attempt) {
            lock.unlock();
            if (write) {
                InvalidateGPUMemory(reinterpret_cast<u8*>(ptr + address), LICHII_PAGESIZE);
            } else {
                DownloadFromRasterizer(address, LICHII_PAGESIZE);
            }
            lock.lock();
            const auto [current_ptr, current_type, current_block] =
                current_page_table->entries[page].PointerTypeBlock(true);
            if (current_ptr != ptr || current_block != block) {
                return refuse("the page changed under the fault");
            }
            const auto current = (*nce_pages)[page];
            const auto current_base = static_cast<Common::MemoryPermission>(current & NceBaseMask);
            const bool rearmed = current / NceCacheGeneration != state / NceCacheGeneration;
            if (!write) {
                if (current_type == Common::PageType::RasterizerCachedMemory &&
                    True(current_base & access)) {
                    // The download may have been overtaken by a GPU write: retry against the
                    // trap the page carries now rather than trust the bytes that were copied.
                    if (rearmed) {
                        return trap_key(current_block, current);
                    }
                    UpdateNceProtection(address, LICHII_PAGESIZE, [](u32 previous) {
                        return previous | NceReadReady;
                    });
                }
            } else if ((current & NceCached) != 0 && True(current_base & access)) {
                // A cache-marked page is never host-writable, and stage 1 cannot express write
                // without read, so a guest write needs the page back. A page the GPU re-tracked
                // after the invalidation must not be taken: its new buffer would keep the data
                // the store changes.
                if (rearmed) {
                    if (attempt == 3) {
                        return refuse("the GPU kept re-tracking the page");
                    }
                    continue;
                }
                lock.unlock();
                RasterizerMarkRegionCached(address, LICHII_PAGESIZE, false);
                lock.lock();
            }
            const auto resolved = (*nce_pages)[page];
            if (!True(NceHostPermission(resolved) & access)) {
                return refuse("the recovered page still denies the access");
            }
            return trap_key(current_block, resolved);
        }
    }

    std::unique_ptr<Common::SparseLargeVector<u32>> nce_pages;
    std::mutex nce_page_mutex;
#endif
#ifdef HAS_HYPERVISOR
    std::shared_ptr<HvVm> hv_vm;
#endif

    Core::System& system;
    Tegra::MaxwellDeviceMemoryManager* gpu_device_memory{};
    Common::PageTable* current_page_table = nullptr;

    std::array<VideoCore::RasterizerDownloadArea, Core::Hardware::NUM_CPU_CORES> rasterizer_read_areas{};
    std::array<u64, Core::Hardware::NUM_CPU_CORES> read_area_generations{};
    std::atomic<u64> read_trap_generation{};
    std::array<std::atomic<ArmedL2*>, ARMED_L1_COUNT> armed_l1{};
    std::vector<std::unique_ptr<ArmedL2>> armed_l2_storage;
    std::set<u64> armed_read_traps_overflow;
    std::atomic<size_t> armed_read_trap_count{};
    std::atomic<size_t> armed_overflow_count{};
    Common::NativeMutex read_trap_mutex;
    ReadTrapSequence read_trap_sequence; ///< RasterizerArmReadTraps against lock-free uncaches
    std::array<std::atomic<FastmemRoL2*>, ARMED_L1_COUNT> fastmem_ro_l1{};
    std::vector<std::unique_ptr<FastmemRoL2>> fastmem_ro_l2_storage;
    Common::NativeMutex fastmem_ro_alloc_mutex;
    Common::NativeMutex fastmem_protect_mutex;
    std::array<GPUDirtyState, Core::Hardware::NUM_CPU_CORES + 1> rasterizer_write_areas{};
    std::array<Common::ScratchBuffer<u32>, Core::Hardware::NUM_CPU_CORES + 1> scratch_buffers{};
    std::span<Core::GPUDirtyMemoryManager> gpu_dirty_managers;
    Common::NativeMutex sys_core_guard;
#ifdef __ANDROID__
    std::optional<Common::HeapTracker> heap_tracker;
    Common::HeapTracker* host_buffer{};
#else
    Common::HostMemory* host_buffer{};
#endif
    std::atomic<u64> block_count = 0;
    bool env_selective_read_traps{true};
    bool env_nx2_no_reactive{false};
    bool env_sticky_ro_enabled{true};
    bool env_read_traps_disabled{false};
    bool cached_is_switch2{false};
    bool cached_use_selective{false};
    bool cached_suppress_blanket_reactive{false};
    bool cached_use_sticky_ro{false};
};

Memory::Memory(Core::System& system_) : system{system_} {
    Reset();
}

Memory::~Memory() = default;

void Memory::Reset() {
    impl = std::make_unique<Impl>(system);
}

void Memory::SetCurrentPageTable(Kernel::KProcess& process, Kernel::Svc::CreateProcessFlag flags) {
    impl->SetCurrentPageTable(process, flags);
}

#ifdef HAS_HYPERVISOR
std::shared_ptr<HvVm> Memory::GetHypervisor() const {
    return impl->hv_vm;
}

void Memory::ReleaseHypervisor() {
    std::scoped_lock lock{impl->nce_page_mutex};
    impl->nce_pages.reset();
    impl->hv_vm.reset();
}
#endif

void Memory::MapMemoryRegion(Common::PageTable& page_table, Common::ProcessAddress base, u64 size,
                             Common::PhysicalAddress target, Common::MemoryPermission perms,
                             bool separate_heap) {
    impl->MapMemoryRegion(page_table, base, size, target, perms, separate_heap);
}

void Memory::UnmapRegion(Common::PageTable& page_table, Common::ProcessAddress base, u64 size,
                         bool separate_heap) {
    impl->UnmapRegion(page_table, base, size, separate_heap);
}

void Memory::ProtectRegion(Common::PageTable& page_table, Common::ProcessAddress vaddr, u64 size,
                           Common::MemoryPermission perms) {
    impl->ProtectRegion(page_table, GetInteger(vaddr), size, perms);
}

bool Memory::IsValidVirtualAddress(const Common::ProcessAddress vaddr) const {
    const auto& page_table = *impl->current_page_table;
    const size_t page = vaddr >> LICHII_PAGEBITS;
    if (page >= page_table.entries.size()) {
        return false;
    }
    const auto [pointer, type, _] = page_table.entries[page].PointerTypeBlock();
    return pointer != 0 || type == Common::PageType::RasterizerCachedMemory ||
           type == Common::PageType::DebugMemory;
}

bool Memory::IsValidVirtualAddressRange(Common::ProcessAddress base, u64 size) const {
    Common::ProcessAddress end = base + size;
    if (end < base) {
        return false;
    }
    Common::ProcessAddress page = Common::AlignDown(GetInteger(base), LICHII_PAGESIZE);

    for (; page < end; page += LICHII_PAGESIZE) {
        if (!IsValidVirtualAddress(page)) {
            return false;
        }
    }

    return true;
}

u8* Memory::GetPointer(Common::ProcessAddress vaddr) {
    return impl->GetPointer(vaddr);
}

u8* Memory::GetPointerSilent(Common::ProcessAddress vaddr) {
    return impl->GetPointerSilent(vaddr);
}

const u8* Memory::GetPointer(Common::ProcessAddress vaddr) const {
    return impl->GetPointer(vaddr);
}

u8 Memory::Read8(const Common::ProcessAddress addr) {
    return impl->Read8(addr);
}

u16 Memory::Read16(const Common::ProcessAddress addr) {
    return impl->Read16(addr);
}

u32 Memory::Read32(const Common::ProcessAddress addr) {
    return impl->Read32(addr);
}

bool Memory::Read32Acquire(const Common::ProcessAddress addr, u32& value) {
    return impl->Read32Acquire(addr, value);
}

u64 Memory::Read64(const Common::ProcessAddress addr) {
    return impl->Read64(addr);
}

void Memory::Write8(Common::ProcessAddress addr, u8 data) {
    impl->Write8(addr, data);
}

void Memory::Write16(Common::ProcessAddress addr, u16 data) {
    impl->Write16(addr, data);
}

void Memory::Write32(Common::ProcessAddress addr, u32 data) {
    impl->Write32(addr, data);
}

void Memory::Write64(Common::ProcessAddress addr, u64 data) {
    impl->Write64(addr, data);
}

bool Memory::WriteExclusive8(Common::ProcessAddress addr, u8 data, u8 expected) {
    return impl->WriteExclusive8(addr, data, expected);
}

bool Memory::WriteExclusive16(Common::ProcessAddress addr, u16 data, u16 expected) {
    return impl->WriteExclusive16(addr, data, expected);
}

bool Memory::WriteExclusive32(Common::ProcessAddress addr, u32 data, u32 expected) {
    return impl->WriteExclusive32(addr, data, expected);
}

bool Memory::WriteExclusive64(Common::ProcessAddress addr, u64 data, u64 expected) {
    return impl->WriteExclusive64(addr, data, expected);
}

bool Memory::WriteExclusive128(Common::ProcessAddress addr, u128 data, u128 expected) {
    return impl->WriteExclusive128(addr, data, expected);
}

std::string Memory::ReadCString(Common::ProcessAddress vaddr, std::size_t max_length) {
    return impl->ReadCString(vaddr, max_length);
}

bool Memory::ReadBlock(const Common::ProcessAddress src_addr, void* dest_buffer,
                       const std::size_t size) {
    return impl->ReadBlockImpl(src_addr, dest_buffer, size, false);
}

bool Memory::ReadBlockUnsafe(const Common::ProcessAddress src_addr, void* dest_buffer,
                             const std::size_t size) {
    return impl->ReadBlockImpl(src_addr, dest_buffer, size, true);
}

const u8* Memory::GetSpan(const VAddr src_addr, const std::size_t size) const {
    return impl->GetSpan(src_addr, size);
}

u8* Memory::GetSpan(const VAddr src_addr, const std::size_t size) {
    return impl->GetSpan(src_addr, size);
}

bool Memory::WriteBlock(const Common::ProcessAddress dest_addr, const void* src_buffer,
                        const std::size_t size) {
    return impl->WriteBlockImpl(dest_addr, src_buffer, size, false);
}

bool Memory::WriteBlockUnsafe(const Common::ProcessAddress dest_addr, const void* src_buffer,
                              const std::size_t size) {
    return impl->WriteBlockImpl(dest_addr, src_buffer, size, true);
}

bool Memory::CopyBlock(Common::ProcessAddress dest_addr, Common::ProcessAddress src_addr,
                       const std::size_t size) {
    return impl->CopyBlock(dest_addr, src_addr, size);
}

bool Memory::ZeroBlock(Common::ProcessAddress dest_addr, const std::size_t size) {
    return impl->ZeroBlock(dest_addr, size);
}

void Memory::SetGPUDirtyManagers(std::span<Core::GPUDirtyMemoryManager> managers) {
    impl->gpu_dirty_managers = managers;
}

Result Memory::InvalidateDataCache(Common::ProcessAddress dest_addr, const std::size_t size) {
    return impl->InvalidateDataCache(dest_addr, size);
}

Result Memory::StoreDataCache(Common::ProcessAddress dest_addr, const std::size_t size) {
    return impl->StoreDataCache(dest_addr, size);
}

Result Memory::FlushDataCache(Common::ProcessAddress dest_addr, const std::size_t size) {
    return impl->FlushDataCache(dest_addr, size);
}

void Memory::RasterizerMarkRegionCached(Common::ProcessAddress vaddr, u64 size, bool cached) {
    impl->RasterizerMarkRegionCached(GetInteger(vaddr), size, cached);
}

void Memory::RasterizerArmReadTraps(Common::ProcessAddress vaddr, u64 size) {
    impl->RasterizerArmReadTraps(GetInteger(vaddr), size);
}

void Memory::MarkRegionDebug(Common::ProcessAddress vaddr, u64 size, bool debug) {
    impl->MarkRegionDebug(GetInteger(vaddr), size, debug);
}

bool Memory::InvalidateNCE(Common::ProcessAddress vaddr, size_t size) {
    [[maybe_unused]] bool mapped = true;
    [[maybe_unused]] bool rasterizer = false;

    u8* const ptr = impl->GetPointerImpl(
        GetInteger(vaddr),
        [&] {
            LOG_ERROR(HW_Memory, "Unmapped InvalidateNCE for {} bytes @ {:#x}", size,
                      GetInteger(vaddr));
            mapped = false;
        },
        [&] { rasterizer = true; });
    if (rasterizer) {
        impl->InvalidateGPUMemory(ptr, size);
    }

#ifdef __ANDROID__
    if (!rasterizer && mapped) {
        impl->host_buffer->DeferredMapSeparateHeap(GetInteger(vaddr));
    }
#endif

    return mapped && ptr != nullptr;
}

#ifdef HAS_NATIVE_PAGE_PROTECTION
std::optional<u64> Memory::RecoverNceAccess(u64 fault_address, bool write,
                                           std::optional<u64> prior_trap, bool* guest_unmapped) {
    return impl->RecoverNceAccess(fault_address, write, prior_trap, guest_unmapped);
}
#endif

bool Memory::InvalidateSeparateHeap(void* fault_address) {
#ifdef __ANDROID__
    return impl->host_buffer->DeferredMapSeparateHeap(static_cast<u8*>(fault_address));
#else
    return false;
#endif
}

} // namespace Core::Memory
