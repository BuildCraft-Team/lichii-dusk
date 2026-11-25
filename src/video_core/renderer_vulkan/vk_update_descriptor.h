// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <cstring>
#include <memory>
#include <span>
#include <variant>
#include <vector>
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;
class Scheduler;

struct DescriptorAddress {
    VkDeviceAddress address;
    VkDeviceSize range;
    VkFormat format;
    u32 pad{};
};

union DescriptorUpdateEntry {
    DescriptorUpdateEntry() = default;
    DescriptorUpdateEntry(VkDescriptorImageInfo image_) : image{image_} {}
    DescriptorUpdateEntry(VkDescriptorBufferInfo buffer_) : buffer{buffer_} {}
    DescriptorUpdateEntry(VkBufferView texel_buffer_) : texel_buffer{texel_buffer_} {}
    DescriptorUpdateEntry(DescriptorAddress address_) : address{address_} {}
    std::monostate empty{};
    VkDescriptorImageInfo image;
    VkDescriptorBufferInfo buffer;
    VkBufferView texel_buffer;
    DescriptorAddress address;
    u64 raw[3];
};
static_assert(sizeof(DescriptorUpdateEntry) == 24);
static_assert(offsetof(VkDescriptorImageInfo, imageLayout) == 16);

[[nodiscard]] inline bool DescriptorEntryEqual(const DescriptorUpdateEntry& a,
                                               const DescriptorUpdateEntry& b) noexcept {
    u64 aw[3];
    u64 bw[3];
    std::memcpy(aw, &a, sizeof(aw));
    std::memcpy(bw, &b, sizeof(bw));
    return ((aw[0] ^ bw[0]) | (aw[1] ^ bw[1]) | (aw[2] ^ bw[2])) == 0;
}

class UpdateDescriptorQueue final {
    // This should be plenty for the vast majority of cases. Most desktop platforms only
    // provide up to 3 swapchain images.
    static constexpr size_t FRAMES_IN_FLIGHT = 8;
    static constexpr size_t DEFAULT_REQUIRED_ENTRIES = 0x400;

public:
    static constexpr size_t GUEST_FRAME_PAYLOAD_SIZE = 0x80000;
    static constexpr size_t COMPUTE_FRAME_PAYLOAD_SIZE = 0x20000;

    explicit UpdateDescriptorQueue(const Device& device_, size_t frame_payload_size_,
                                   bool supports_descriptor_buffer_ = false);
    ~UpdateDescriptorQueue();

    [[nodiscard]] bool UsesDescriptorBuffer() const noexcept {
        return use_descriptor_buffer;
    }

    void TickFrame();

#if defined(__clang__) || defined(__GNUC__)
    [[gnu::always_inline]] inline
#elif defined(_MSC_VER)
    __forceinline
#else
    inline
#endif
    void Acquire(Scheduler& scheduler, size_t required_entries = 0,
                 bool use_descriptor_buffer_ = false) {
        use_descriptor_buffer = supports_descriptor_buffer && use_descriptor_buffer_;
        const size_t reserve = required_entries > 0 ? required_entries : DEFAULT_REQUIRED_ENTRIES;
        if (static_cast<size_t>(payload_end - payload_cursor) >= reserve) [[likely]] {
            upload_start = payload_cursor;
            return;
        }
        AcquireSlow(scheduler, reserve);
    }

    const DescriptorUpdateEntry* UpdateData() const noexcept {
        return upload_start;
    }

    size_t UpdateCount() const noexcept {
        return upload_start ? static_cast<size_t>(payload_cursor - upload_start) : 0;
    }

    void ReplaceSampledImage(size_t entry, VkImageView image_view) {
        upload_start[entry].image.imageView = image_view;
    }

    void AddSampledImage(VkImageView image_view, VkSampler sampler) {
        DescriptorUpdateEntry& entry = *(payload_cursor++);
        entry.image.sampler = sampler;
        entry.image.imageView = image_view;
        entry.raw[2] = 0;
        entry.image.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    }

    void AddImage(VkImageView image_view) {
        DescriptorUpdateEntry& entry = *(payload_cursor++);
        entry.image.sampler = VK_NULL_HANDLE;
        entry.image.imageView = image_view;
        entry.raw[2] = 0;
        entry.image.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    }

    void AddBuffer(VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size) {
        *(payload_cursor++) = VkDescriptorBufferInfo{
            .buffer = buffer,
            .offset = offset,
            .range = size,
        };
    }

    void AddBuffer(VkBuffer buffer, VkDeviceAddress base_address, VkDeviceSize offset,
                   VkDeviceSize size) {
        if (!use_descriptor_buffer) {
            AddBuffer(buffer, offset, size);
            return;
        }
        *(payload_cursor++) = DescriptorAddress{
            .address = base_address == 0 ? 0 : base_address + offset,
            .range = base_address == 0 ? VK_WHOLE_SIZE : size,
            .format = VK_FORMAT_UNDEFINED,
            .pad = 0,
        };
    }

    void AddTexelBuffer(VkBufferView texel_buffer) {
        DescriptorUpdateEntry& entry = *(payload_cursor++);
        entry.raw[1] = 0;
        entry.raw[2] = 0;
        entry.texel_buffer = texel_buffer;
    }

    /// Entries an earlier draw added (delta draws).
    void AddEntries(std::span<const DescriptorUpdateEntry> entries) {
        std::memcpy(payload_cursor, entries.data(), entries.size_bytes());
        payload_cursor += entries.size();
    }

    void AddTexelBuffer(VkBufferView texel_buffer, VkDeviceAddress base_address,
                        VkDeviceSize offset, VkDeviceSize size, VkFormat format) {
        if (!use_descriptor_buffer) {
            AddTexelBuffer(texel_buffer);
            return;
        }
        *(payload_cursor++) = DescriptorAddress{
            .address = base_address == 0 ? 0 : base_address + offset,
            .range = base_address == 0 ? VK_WHOLE_SIZE : size,
            .format = format,
            .pad = 0,
        };
    }

private:
#if defined(__clang__) || defined(__GNUC__)
    [[gnu::noinline, gnu::cold]]
#elif defined(_MSC_VER)
    __declspec(noinline)
#endif
    void AcquireSlow(Scheduler& scheduler, size_t reserve);

    const Device& device;
    size_t frame_payload_size;
    const size_t maximum_frame_payload_size;
    const bool supports_descriptor_buffer;
    bool use_descriptor_buffer{false};
    size_t frame_index{0};
    DescriptorUpdateEntry* payload_cursor = nullptr;
    DescriptorUpdateEntry* payload_start = nullptr;
    DescriptorUpdateEntry* payload_end = nullptr;
    DescriptorUpdateEntry* upload_start = nullptr;
    std::unique_ptr<DescriptorUpdateEntry[]> payload;
    bool growth_disabled{};
    bool fallback_reported{};
};

// TODO: should these be separate classes instead?
using GuestDescriptorQueue = UpdateDescriptorQueue;
using ComputePassDescriptorQueue = UpdateDescriptorQueue;

} // namespace Vulkan
