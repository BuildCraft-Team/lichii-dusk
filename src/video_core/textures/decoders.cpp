// SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <span>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "common/alignment.h"
#include "common/assert.h"
#include "common/bit_util.h"
#include "common/div_ceil.h"
#include "video_core/gpu.h"
#include "video_core/textures/decoders.h"

namespace Tegra::Texture {
namespace {
constexpr u32 NativeGobOffset(u32 offset, bool native_tiling) {
    if (!native_tiling) return offset;
    const u32 difference = ((offset >> 5) ^ (offset >> 6)) & 1;
    return offset ^ (difference << 5) ^ (difference << 6);
}
template <u32 mask>
constexpr u32 pdep(u32 value) {
    u32 result = 0;
    u32 m = mask;
    for (u32 bit = 1; m; bit += bit) {
        if (value & bit)
            result |= m & (~m + 1);
        m &= m - 1;
    }
    return result;
}

template <u32 mask, u32 incr_amount>
void incrpdep(u32& value) {
    static constexpr u32 swizzled_incr = pdep<mask>(incr_amount);
    value = ((value | ~mask) + swizzled_incr) & mask;
}

// Where each 16-byte unit of a GOB row lies within the GOB, by row (y & 7) and unit (x / 16 & 3).
// The 16 bytes of a unit are contiguous. A GOB's own offset is a multiple of GOB_SIZE, so the
// native tiling's swap of bits 5 and 6 only moves units within it.
constexpr std::array<u32, GOB_SIZE_Y * 4> MakeGobUnitOffsets(bool native_tiling) {
    std::array<u32, GOB_SIZE_Y * 4> offsets{};
    for (u32 row = 0; row < GOB_SIZE_Y; ++row) {
        for (u32 unit = 0; unit < 4; ++unit) {
            offsets[row * 4 + unit] = NativeGobOffset(
                pdep<SWIZZLE_X_BITS>(unit * 16) | pdep<SWIZZLE_Y_BITS>(row), native_tiling);
        }
    }
    return offsets;
}

constexpr std::array<std::array<u32, GOB_SIZE_Y * 4>, 2> GOB_UNIT_OFFSETS{
    MakeGobUnitOffsets(false),
    MakeGobUnitOffsets(true),
};

// Within a 512-byte GOB, bit 4 (+0x10) is always (y & 1) and bit 8 (+0x100) is always (unit >> 1),
// untouched by native_tiling (which only swaps bits 5 and 6). Thus for every row pair (2k, 2k+1)
// and every 16-byte unit u in 0..3, (row 2k, unit u) and (row 2k+1, unit u) form a contiguous
// 32-byte block in the GOB, and units 2..3 sit at exact +0x100 from units 0..1.
template <bool NATIVE_TILING>
constexpr bool VerifyGobPairLayout() {
    constexpr const auto& tbl = GOB_UNIT_OFFSETS[NATIVE_TILING ? 1 : 0];
    for (u32 k = 0; k < 4; ++k) {
        const u32 y0 = k * 2;
        const u32 y1 = y0 + 1;
        for (u32 u = 0; u < 4; ++u) {
            if (tbl[y1 * 4 + u] != tbl[y0 * 4 + u] + 16U) {
                return false;
            }
        }
        if (tbl[y0 * 4 + 2] != tbl[y0 * 4 + 0] + 256U ||
            tbl[y0 * 4 + 3] != tbl[y0 * 4 + 1] + 256U) {
            return false;
        }
    }
    return true;
}
static_assert(VerifyGobPairLayout<false>());
static_assert(VerifyGobPairLayout<true>());

template <bool TO_LINEAR, bool NATIVE_TILING>
#if defined(__clang__) || defined(__GNUC__)
[[gnu::always_inline]] inline
#elif defined(_MSC_VER)
__forceinline
#endif
void CopyFullGob512(u8* __restrict dst_base, const u8* __restrict src_base,
                    size_t pitch) noexcept {
    constexpr const auto& tbl = GOB_UNIT_OFFSETS[NATIVE_TILING ? 1 : 0];
    const auto copy_pair = [&](u32 k) noexcept {
        const u32 y0 = k * 2;
        const u32 off0 = tbl[y0 * 4 + 0];
        const u32 off1 = tbl[y0 * 4 + 1];
#if defined(__AVX2__)
        if constexpr (TO_LINEAR) {
            // Swizzle: linear src -> block-linear GOB dst
            const u8* const s0 = src_base + static_cast<size_t>(y0) * pitch;
            const u8* const s1 = s0 + pitch;
            const __m256i r0_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0));
            const __m256i r0_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 32));
            const __m256i r1_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1));
            const __m256i r1_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + 32));
            const __m256i g0 = _mm256_permute2x128_si256(r0_lo, r1_lo, 0x20);
            const __m256i g1 = _mm256_permute2x128_si256(r0_lo, r1_lo, 0x31);
            const __m256i g2 = _mm256_permute2x128_si256(r0_hi, r1_hi, 0x20);
            const __m256i g3 = _mm256_permute2x128_si256(r0_hi, r1_hi, 0x31);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_base + off0), g0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_base + off1), g1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_base + off0 + 256), g2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_base + off1 + 256), g3);
        } else {
            // Unswizzle: block-linear GOB src -> linear dst
            u8* const d0 = dst_base + static_cast<size_t>(y0) * pitch;
            u8* const d1 = d0 + pitch;
            const __m256i g0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_base + off0));
            const __m256i g1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_base + off1));
            const __m256i g2 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_base + off0 + 256));
            const __m256i g3 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_base + off1 + 256));
            const __m256i r0_lo = _mm256_permute2x128_si256(g0, g1, 0x20);
            const __m256i r1_lo = _mm256_permute2x128_si256(g0, g1, 0x31);
            const __m256i r0_hi = _mm256_permute2x128_si256(g2, g3, 0x20);
            const __m256i r1_hi = _mm256_permute2x128_si256(g2, g3, 0x31);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0), r0_lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + 32), r0_hi);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1), r1_lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + 32), r1_hi);
        }
#else
        if constexpr (TO_LINEAR) {
            const u8* const s0 = src_base + static_cast<size_t>(y0) * pitch;
            const u8* const s1 = s0 + pitch;
            std::memcpy(dst_base + off0, s0 + 0, 16);
            std::memcpy(dst_base + off1, s0 + 16, 16);
            std::memcpy(dst_base + off0 + 256, s0 + 32, 16);
            std::memcpy(dst_base + off1 + 256, s0 + 48, 16);
            std::memcpy(dst_base + off0 + 16, s1 + 0, 16);
            std::memcpy(dst_base + off1 + 16, s1 + 16, 16);
            std::memcpy(dst_base + off0 + 272, s1 + 32, 16);
            std::memcpy(dst_base + off1 + 272, s1 + 48, 16);
        } else {
            u8* const d0 = dst_base + static_cast<size_t>(y0) * pitch;
            u8* const d1 = d0 + pitch;
            std::memcpy(d0 + 0, src_base + off0, 16);
            std::memcpy(d0 + 16, src_base + off1, 16);
            std::memcpy(d0 + 32, src_base + off0 + 256, 16);
            std::memcpy(d0 + 48, src_base + off1 + 256, 16);
            std::memcpy(d1 + 0, src_base + off0 + 16, 16);
            std::memcpy(d1 + 16, src_base + off1 + 16, 16);
            std::memcpy(d1 + 32, src_base + off0 + 272, 16);
            std::memcpy(d1 + 48, src_base + off1 + 272, 16);
        }
#endif
    };
    copy_pair(0);
    copy_pair(1);
    copy_pair(2);
    copy_pair(3);
}

template <bool TO_LINEAR, bool NATIVE_TILING>
void SwizzleBlock16(std::span<u8> output, std::span<const u8> input, u32 width, u32 height,
                    u32 depth, u32 block_height, u32 block_depth, u32 pitch, u32 block_size,
                    u32 slice_size, u32 block_depth_mask, u32 x_shift) noexcept {
    constexpr const auto& unit_offsets = GOB_UNIT_OFFSETS[NATIVE_TILING ? 1 : 0];
    const u32 full_gobs_wide = width / 4U;
    const u32 gobs_wide = Common::DivCeil(width, 4U);
    const u32 gobs_high = Common::DivCeilLog2(height, GOB_SIZE_Y_SHIFT);
    const u32 block_gobs = 1U << block_height;
    const size_t pitch_sz = pitch;
    u8* const out_ptr = output.data();
    const u8* const in_ptr = input.data();

    for (u32 slice = 0; slice < depth; ++slice) {
        const size_t offset_z =
            static_cast<size_t>(slice >> block_depth) * slice_size +
            (static_cast<size_t>(slice & block_depth_mask) << (GOB_SIZE_SHIFT + block_height));
        const size_t slice_linear = static_cast<size_t>(slice) * pitch_sz * height;
        for (u32 block_y = 0; block_y * block_gobs < gobs_high; ++block_y) {
            const u32 gob_rows = (std::min)(block_gobs, gobs_high - block_y * block_gobs);
            const size_t block_y_base = offset_z + static_cast<size_t>(block_y) * block_size;
            for (u32 gob_x = 0; gob_x < gobs_wide; ++gob_x) {
                const bool full_x = gob_x < full_gobs_wide;
                const u32 units = full_x ? 4U : (width - gob_x * 4U);
                size_t gob_offset = block_y_base + (static_cast<size_t>(gob_x) << x_shift);
                const size_t linear_col_base = slice_linear + static_cast<size_t>(gob_x) * 64U;
                for (u32 gob_y = 0; gob_y < gob_rows; ++gob_y, gob_offset += GOB_SIZE) {
                    const u32 first_line = (block_y * block_gobs + gob_y) * GOB_SIZE_Y;
                    const u32 lines = (std::min)(GOB_SIZE_Y, height - first_line);
                    const size_t linear_gob_base =
                        linear_col_base + static_cast<size_t>(first_line) * pitch_sz;
                    if (full_x && lines == GOB_SIZE_Y) [[likely]] {
                        if constexpr (TO_LINEAR) {
                            CopyFullGob512<true, NATIVE_TILING>(
                                out_ptr + gob_offset, in_ptr + linear_gob_base, pitch_sz);
                        } else {
                            CopyFullGob512<false, NATIVE_TILING>(
                                out_ptr + linear_gob_base, in_ptr + gob_offset, pitch_sz);
                        }
                        continue;
                    }
                    for (u32 row = 0; row < lines; ++row) {
                        const u32* const row_offsets = &unit_offsets[row * 4];
                        const size_t lin_row = linear_gob_base + static_cast<size_t>(row) * pitch_sz;
                        if constexpr (TO_LINEAR) {
                            const u8* const src = in_ptr + lin_row;
                            u8* const gob_dst = out_ptr + gob_offset;
                            for (u32 unit = 0; unit < units; ++unit) {
                                std::memcpy(gob_dst + row_offsets[unit], src + unit * 16, 16);
                            }
                        } else {
                            u8* const dst = out_ptr + lin_row;
                            const u8* const gob_src = in_ptr + gob_offset;
                            for (u32 unit = 0; unit < units; ++unit) {
                                std::memcpy(dst + unit * 16, gob_src + row_offsets[unit], 16);
                            }
                        }
                    }
                }
            }
        }
    }
}

template <bool TO_LINEAR, u32 BYTES_PER_PIXEL>
void SwizzleImpl(std::span<u8> output, std::span<const u8> input, u32 width, u32 height, u32 depth,
                 u32 block_height, u32 block_depth, u32 stride, bool native_tiling) {
    // The origin of the transformation can be configured here, leave it as zero as the current API
    // doesn't expose it.
    static constexpr u32 origin_x = 0;
    static constexpr u32 origin_y = 0;
    static constexpr u32 origin_z = 0;

    // We can configure here a custom pitch
    // As it's not exposed 'width * BYTES_PER_PIXEL' will be the expected pitch.
    const u32 pitch = width * BYTES_PER_PIXEL;

    const u32 gobs_in_x = Common::DivCeilLog2(stride, GOB_SIZE_X_SHIFT);
    const u32 block_size = gobs_in_x << (GOB_SIZE_SHIFT + block_height + block_depth);
    const u32 slice_size =
        Common::DivCeilLog2(height, block_height + GOB_SIZE_Y_SHIFT) * block_size;

    const u32 block_height_mask = (1U << block_height) - 1;
    const u32 block_depth_mask = (1U << block_depth) - 1;
    const u32 x_shift = GOB_SIZE_SHIFT + block_height + block_depth;

    if constexpr (BYTES_PER_PIXEL == 16 && origin_x == 0 && origin_y == 0 && origin_z == 0) {
        if (native_tiling) {
            SwizzleBlock16<TO_LINEAR, true>(output, input, width, height, depth, block_height,
                                            block_depth, pitch, block_size, slice_size,
                                            block_depth_mask, x_shift);
        } else {
            SwizzleBlock16<TO_LINEAR, false>(output, input, width, height, depth, block_height,
                                             block_depth, pitch, block_size, slice_size,
                                             block_depth_mask, x_shift);
        }
        return;
    }

    for (u32 slice = 0; slice < depth; ++slice) {
        const u32 z = slice + origin_z;
        const u32 offset_z = (z >> block_depth) * slice_size +
                             ((z & block_depth_mask) << (GOB_SIZE_SHIFT + block_height));
        for (u32 line = 0; line < height; ++line) {
            const u32 y = line + origin_y;
            const u32 swizzled_y = pdep<SWIZZLE_Y_BITS>(y);

            const u32 block_y = y >> GOB_SIZE_Y_SHIFT;
            const u32 offset_y = (block_y >> block_height) * block_size +
                                 ((block_y & block_height_mask) << GOB_SIZE_SHIFT);

            u32 swizzled_x = pdep<SWIZZLE_X_BITS>(origin_x * BYTES_PER_PIXEL);
            for (u32 column = 0; column < width;
                 ++column, incrpdep<SWIZZLE_X_BITS, BYTES_PER_PIXEL>(swizzled_x)) {
                const u32 x = (column + origin_x) * BYTES_PER_PIXEL;
                const u32 offset_x = (x >> GOB_SIZE_X_SHIFT) << x_shift;

                const u32 base_swizzled_offset = offset_z + offset_y + offset_x;
                const u32 swizzled_offset = NativeGobOffset(base_swizzled_offset + (swizzled_x | swizzled_y), native_tiling);

                const u32 unswizzled_offset =
                    slice * pitch * height + line * pitch + column * BYTES_PER_PIXEL;

                u8* const dst = &output[TO_LINEAR ? swizzled_offset : unswizzled_offset];
                const u8* const src = &input[TO_LINEAR ? unswizzled_offset : swizzled_offset];

                std::memcpy(dst, src, BYTES_PER_PIXEL);
            }
        }
    }
}

template <bool TO_LINEAR, u32 BYTES_PER_PIXEL>
void SwizzleSubrectImpl(std::span<u8> output, std::span<const u8> input, u32 width, u32 height,
                        u32 depth, u32 origin_x, u32 origin_y, u32 extent_x, u32 num_lines,
                        u32 block_height, u32 block_depth, u32 pitch_linear, bool native_tiling) {
    // The origin of the transformation can be configured here, leave it as zero as the current API
    // doesn't expose it.
    static constexpr u32 origin_z = 0;

    // We can configure here a custom pitch
    // As it's not exposed 'width * BYTES_PER_PIXEL' will be the expected pitch.
    const u32 pitch = pitch_linear;
    const u32 stride = Common::AlignUpLog2(width * BYTES_PER_PIXEL, GOB_SIZE_X_SHIFT);

    const u32 gobs_in_x = Common::DivCeilLog2(stride, GOB_SIZE_X_SHIFT);
    const u32 block_size = gobs_in_x << (GOB_SIZE_SHIFT + block_height + block_depth);
    const u32 slice_size =
        Common::DivCeilLog2(height, block_height + GOB_SIZE_Y_SHIFT) * block_size;

    const u32 block_height_mask = (1U << block_height) - 1;
    const u32 block_depth_mask = (1U << block_depth) - 1;
    const u32 x_shift = GOB_SIZE_SHIFT + block_height + block_depth;

    u32 unprocessed_lines = num_lines;
    u32 extent_y = (std::min)(num_lines, height - origin_y);
    // Power of two pixels never straddle a 16-byte unit: copy each row in runs of whole units
    // (and the partial ones at its ends) from the unit table.
    constexpr bool unit_runs = std::has_single_bit(BYTES_PER_PIXEL);
    [[maybe_unused]] const auto& unit_offsets = GOB_UNIT_OFFSETS[native_tiling ? 1 : 0];

    for (u32 slice = 0; slice < depth; ++slice) {
        const u32 z = slice + origin_z;
        const u32 offset_z = (z >> block_depth) * slice_size +
                             ((z & block_depth_mask) << (GOB_SIZE_SHIFT + block_height));
        const u32 lines_in_y = (std::min)(unprocessed_lines, extent_y);
        for (u32 line = 0; line < lines_in_y; ++line) {
            const u32 y = line + origin_y;
            const u32 swizzled_y = pdep<SWIZZLE_Y_BITS>(y);

            const u32 block_y = y >> GOB_SIZE_Y_SHIFT;
            const u32 offset_y = (block_y >> block_height) * block_size +
                                 ((block_y & block_height_mask) << GOB_SIZE_SHIFT);

            if constexpr (unit_runs) {
                const u32* const row_offsets = &unit_offsets[(y & (GOB_SIZE_Y - 1)) * 4];
                const u32 x_begin = origin_x * BYTES_PER_PIXEL;
                const u32 x_end = (origin_x + extent_x) * BYTES_PER_PIXEL;
                const u32 row_linear = slice * pitch * height + line * pitch;
                for (u32 x = x_begin; x < x_end;) {
                    const u32 run = (std::min)(16 - (x & 15), x_end - x);
                    const u32 swizzled_offset = offset_z + offset_y +
                                                ((x >> GOB_SIZE_X_SHIFT) << x_shift) +
                                                row_offsets[(x >> 4) & 3] + (x & 15);
                    const u32 unswizzled_offset = row_linear + (x - x_begin);
                    u8* const dst = &output[TO_LINEAR ? swizzled_offset : unswizzled_offset];
                    const u8* const src = &input[TO_LINEAR ? unswizzled_offset : swizzled_offset];
                    std::memcpy(dst, src, run);
                    x += run;
                }
                continue;
            }

            u32 swizzled_x = pdep<SWIZZLE_X_BITS>(origin_x * BYTES_PER_PIXEL);
            for (u32 column = 0; column < extent_x;
                 ++column, incrpdep<SWIZZLE_X_BITS, BYTES_PER_PIXEL>(swizzled_x)) {
                const u32 x = (column + origin_x) * BYTES_PER_PIXEL;
                const u32 offset_x = (x >> GOB_SIZE_X_SHIFT) << x_shift;

                const u32 base_swizzled_offset = offset_z + offset_y + offset_x;
                const u32 swizzled_offset = NativeGobOffset(base_swizzled_offset + (swizzled_x | swizzled_y), native_tiling);

                const u32 unswizzled_offset =
                    slice * pitch * height + line * pitch + column * BYTES_PER_PIXEL;

                u8* const dst = &output[TO_LINEAR ? swizzled_offset : unswizzled_offset];
                const u8* const src = &input[TO_LINEAR ? unswizzled_offset : swizzled_offset];

                std::memcpy(dst, src, BYTES_PER_PIXEL);
            }
        }
        unprocessed_lines -= lines_in_y;
        if (unprocessed_lines == 0) {
            return;
        }
    }
}

template <bool TO_LINEAR>
void Swizzle(std::span<u8> output, std::span<const u8> input, u32 bytes_per_pixel, u32 width,
             u32 height, u32 depth, u32 block_height, u32 block_depth, u32 stride_alignment, bool native_tiling) {
    switch (bytes_per_pixel) {
#define BPP_CASE(x)                                                                                \
    case x:                                                                                        \
        return SwizzleImpl<TO_LINEAR, x>(output, input, width, height, depth, block_height,        \
                                         block_depth, stride_alignment, native_tiling);
        BPP_CASE(1)
        BPP_CASE(2)
        BPP_CASE(3)
        BPP_CASE(4)
        BPP_CASE(6)
        BPP_CASE(8)
        BPP_CASE(12)
        BPP_CASE(16)
#undef BPP_CASE
    default:
        ASSERT_MSG(false, "Invalid bytes_per_pixel={}", bytes_per_pixel);
        break;
    }
}

} // Anonymous namespace

void UnswizzleTexture(std::span<u8> output, std::span<const u8> input, u32 bytes_per_pixel,
                      u32 width, u32 height, u32 depth, u32 block_height, u32 block_depth,
                      u32 stride_alignment, bool native_tiling) {
    const u32 stride = Common::AlignUpLog2(width, stride_alignment) * bytes_per_pixel;
    const u32 new_bpp = (std::min)(4U, static_cast<u32>(std::countr_zero(width * bytes_per_pixel)));
    width = (width * bytes_per_pixel) >> new_bpp;
    bytes_per_pixel = 1U << new_bpp;
    Swizzle<false>(output, input, bytes_per_pixel, width, height, depth, block_height, block_depth,
                   stride, native_tiling);
}

void SwizzleTexture(std::span<u8> output, std::span<const u8> input, u32 bytes_per_pixel, u32 width,
                    u32 height, u32 depth, u32 block_height, u32 block_depth,
                    u32 stride_alignment, bool native_tiling) {
    const u32 stride = Common::AlignUpLog2(width, stride_alignment) * bytes_per_pixel;
    const u32 new_bpp = (std::min)(4U, static_cast<u32>(std::countr_zero(width * bytes_per_pixel)));
    width = (width * bytes_per_pixel) >> new_bpp;
    bytes_per_pixel = 1U << new_bpp;
    Swizzle<true>(output, input, bytes_per_pixel, width, height, depth, block_height, block_depth,
                  stride, native_tiling);
}

void SwizzleSubrect(std::span<u8> output, std::span<const u8> input, u32 bytes_per_pixel, u32 width,
                    u32 height, u32 depth, u32 origin_x, u32 origin_y, u32 extent_x, u32 extent_y,
                    u32 block_height, u32 block_depth, u32 pitch_linear, bool native_tiling) {
    switch (bytes_per_pixel) {
#define BPP_CASE(x)                                                                                \
    case x:                                                                                        \
        return SwizzleSubrectImpl<true, x>(output, input, width, height, depth, origin_x,          \
                                           origin_y, extent_x, extent_y, block_height,             \
                                           block_depth, pitch_linear, native_tiling);
        BPP_CASE(1)
        BPP_CASE(2)
        BPP_CASE(3)
        BPP_CASE(4)
        BPP_CASE(6)
        BPP_CASE(8)
        BPP_CASE(12)
        BPP_CASE(16)
#undef BPP_CASE
    default:
        ASSERT_MSG(false, "Invalid bytes_per_pixel={}", bytes_per_pixel);
        break;
    }
}

void UnswizzleSubrect(std::span<u8> output, std::span<const u8> input, u32 bytes_per_pixel,
                      u32 width, u32 height, u32 depth, u32 origin_x, u32 origin_y, u32 extent_x,
                      u32 extent_y, u32 block_height, u32 block_depth, u32 pitch_linear, bool native_tiling) {
    switch (bytes_per_pixel) {
#define BPP_CASE(x)                                                                                \
    case x:                                                                                        \
        return SwizzleSubrectImpl<false, x>(output, input, width, height, depth, origin_x,         \
                                            origin_y, extent_x, extent_y, block_height,            \
                                            block_depth, pitch_linear, native_tiling);
        BPP_CASE(1)
        BPP_CASE(2)
        BPP_CASE(3)
        BPP_CASE(4)
        BPP_CASE(6)
        BPP_CASE(8)
        BPP_CASE(12)
        BPP_CASE(16)
#undef BPP_CASE
    default:
        ASSERT_MSG(false, "Invalid bytes_per_pixel={}", bytes_per_pixel);
        break;
    }
}

std::size_t CalculateSize(bool tiled, u32 bytes_per_pixel, u32 width, u32 height, u32 depth,
                          u32 block_height, u32 block_depth) {
    if (tiled) {
        const u32 aligned_width = Common::AlignUpLog2(width * bytes_per_pixel, GOB_SIZE_X_SHIFT);
        const u32 aligned_height = Common::AlignUpLog2(height, GOB_SIZE_Y_SHIFT + block_height);
        const u32 aligned_depth = Common::AlignUpLog2(depth, GOB_SIZE_Z_SHIFT + block_depth);
        return aligned_width * aligned_height * aligned_depth;
    } else {
        return width * height * depth * bytes_per_pixel;
    }
}

u64 GetGOBOffset(u32 width, u32 height, u32 dst_x, u32 dst_y, u32 block_height,
                 u32 bytes_per_pixel) {
    auto div_ceil = [](const u32 x, const u32 y) { return ((x + y - 1) / y); };
    const u32 gobs_in_block = 1 << block_height;
    const u32 y_blocks = GOB_SIZE_Y << block_height;
    const u32 x_per_gob = GOB_SIZE_X / bytes_per_pixel;
    const u32 x_blocks = div_ceil(width, x_per_gob);
    const u32 block_size = GOB_SIZE * gobs_in_block;
    const u32 stride = block_size * x_blocks;
    const u32 base = (dst_y / y_blocks) * stride + (dst_x / x_per_gob) * block_size;
    const u32 relative_y = dst_y % y_blocks;
    return base + (relative_y / GOB_SIZE_Y) * GOB_SIZE;
}

} // namespace Tegra::Texture
