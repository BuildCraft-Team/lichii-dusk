// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <cmath>
#include <cstring>
#include <bit>
#include <numeric>
#include <ranges>
#if defined(__AVX2__) || defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <immintrin.h>
#endif
#include "common/cityhash.h"
#include "common/common_types.h"
#include "common/settings.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/renderer_vulkan/fixed_pipeline_state.h"
#include "video_core/renderer_vulkan/vertex_repack.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"

namespace Vulkan {
namespace {
constexpr size_t POINT = 0;
constexpr size_t LINE = 1;
constexpr size_t POLYGON = 2;
constexpr std::array POLYGON_OFFSET_ENABLE_LUT = {
    POINT,   // Points
    LINE,    // Lines
    LINE,    // LineLoop
    LINE,    // LineStrip
    POLYGON, // Triangles
    POLYGON, // TriangleStrip
    POLYGON, // TriangleFan
    POLYGON, // Quads
    POLYGON, // QuadStrip
    POLYGON, // Polygon
    LINE,    // LinesAdjacency
    LINE,    // LineStripAdjacency
    POLYGON, // TrianglesAdjacency
    POLYGON, // TriangleStripAdjacency
    POLYGON, // Patches
};

constexpr std::array TOPOLOGY_CLASS_REPRESENTATIVE_LUT = {
    Maxwell::PrimitiveTopology::Points,              // Points
    Maxwell::PrimitiveTopology::Lines,               // Lines
    Maxwell::PrimitiveTopology::LineLoop,            // LineLoop
    Maxwell::PrimitiveTopology::LineStrip,           // LineStrip
    Maxwell::PrimitiveTopology::Triangles,           // Triangles
    Maxwell::PrimitiveTopology::Triangles,           // TriangleStrip
    Maxwell::PrimitiveTopology::Triangles,           // TriangleFan
    Maxwell::PrimitiveTopology::Triangles,           // Quads
    Maxwell::PrimitiveTopology::Triangles,           // QuadStrip
    Maxwell::PrimitiveTopology::Triangles,           // Polygon
    Maxwell::PrimitiveTopology::LinesAdjacency,      // LinesAdjacency
    Maxwell::PrimitiveTopology::LinesAdjacency,      // LineStripAdjacency
    Maxwell::PrimitiveTopology::TrianglesAdjacency,  // TrianglesAdjacency
    Maxwell::PrimitiveTopology::TrianglesAdjacency,  // TriangleStripAdjacency
    Maxwell::PrimitiveTopology::Patches,             // Patches
};

bool IsDualSourceBlendFactor(Maxwell::Blend::Factor factor) {
    using F = Maxwell::Blend::Factor;
    switch (factor) {
    case F::Source1Color_D3D:
    case F::OneMinusSource1Color_D3D:
    case F::Source1Alpha_D3D:
    case F::OneMinusSource1Alpha_D3D:
    case F::Source1Color_GL:
    case F::OneMinusSource1Color_GL:
    case F::Source1Alpha_GL:
    case F::OneMinusSource1Alpha_GL:
        return true;
    default:
        return false;
    }
}

bool ComputeAttachment0DualSourceBlend(const Maxwell& regs) {
    if (!regs.blend.enable[0]) {
        return false;
    }
    const auto uses_dual_source = [](const auto& blend) {
        return IsDualSourceBlendFactor(blend.color_source) ||
               IsDualSourceBlendFactor(blend.color_dest) ||
               IsDualSourceBlendFactor(blend.alpha_source) ||
               IsDualSourceBlendFactor(blend.alpha_dest);
    };
    return regs.blend_per_target_enabled ? uses_dual_source(regs.blend_per_target[0])
                                         : uses_dual_source(regs.blend);
}

void RefreshXfbState(VideoCommon::TransformFeedbackState& state, const Maxwell& regs) {
    std::ranges::transform(regs.transform_feedback.controls, state.layouts.begin(),
                           [](const auto& layout) {
                               return VideoCommon::TransformFeedbackState::Layout{
                                   .stream = layout.stream,
                                   .varying_count = layout.varying_count,
                                   .stride = layout.stride,
                               };
                           });
    state.varyings = regs.stream_out_layout;
}
} // Anonymous namespace

u64 FixedPipelineState::DynamicAttributeTypes(const Maxwell& regs) noexcept {
    const auto& attrs = regs.vertex_attrib_format;
    static_assert(Maxwell::NumVertexAttributes == 32);
    static_assert(sizeof(attrs) == 32 * sizeof(u32));
#if defined(__AVX2__)
    const auto* const raw = reinterpret_cast<const __m256i*>(attrs.data());
    const __m256i zero = _mm256_setzero_si256();
    const __m256i c40 = _mm256_set1_epi32(0x40);
    const __m256i c7 = _mm256_set1_epi32(7);
    const __m256i c3 = _mm256_set1_epi32(3);
    const __m256i c4 = _mm256_set1_epi32(4);
    u32 lo = 0;
    u32 hi = 0;
    for (int g = 0; g < 4; ++g) {
        const __m256i v = _mm256_loadu_si256(raw + g);
        const __m256i not_const = _mm256_cmpeq_epi32(_mm256_and_si256(v, c40), zero);
        const __m256i t = _mm256_and_si256(_mm256_srli_epi32(v, 27), c7);
        const __m256i is_3 = _mm256_cmpeq_epi32(t, c3);
        const __m256i is_4 = _mm256_cmpeq_epi32(t, c4);
        const __m256i is_0 = _mm256_cmpeq_epi32(t, zero);
        const __m256i b1 = _mm256_and_si256(_mm256_or_si256(is_3, is_4), not_const);
        const __m256i b0 = _mm256_andnot_si256(_mm256_or_si256(is_0, is_3), not_const);
        lo |= static_cast<u32>(_mm256_movemask_ps(_mm256_castsi256_ps(b0))) << (g * 8);
        hi |= static_cast<u32>(_mm256_movemask_ps(_mm256_castsi256_ps(b1))) << (g * 8);
    }
#if defined(__BMI2__)
    return _pdep_u64(lo, 0x5555555555555555ULL) | _pdep_u64(hi, 0xAAAAAAAAAAAAAAAAULL);
#else
    const auto spread = [](u32 x) noexcept -> u64 {
        u64 v = x;
        v = (v | (v << 16)) & 0x0000FFFF0000FFFFULL;
        v = (v | (v << 8)) & 0x00FF00FF00FF00FFULL;
        v = (v | (v << 4)) & 0x0F0F0F0F0F0F0F0FULL;
        v = (v | (v << 2)) & 0x3333333333333333ULL;
        v = (v | (v << 1)) & 0x5555555555555555ULL;
        return v;
    };
    return spread(lo) | (spread(hi) << 1);
#endif
#elif defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
    const auto* const raw = reinterpret_cast<const __m128i*>(attrs.data());
    const __m128i zero = _mm_setzero_si128();
    const __m128i c40 = _mm_set1_epi32(0x40);
    const __m128i c7 = _mm_set1_epi32(7);
    const __m128i c3 = _mm_set1_epi32(3);
    const __m128i c4 = _mm_set1_epi32(4);
    u32 lo = 0;
    u32 hi = 0;
    for (int g = 0; g < 8; ++g) {
        const __m128i v = _mm_loadu_si128(raw + g);
        const __m128i not_const = _mm_cmpeq_epi32(_mm_and_si128(v, c40), zero);
        const __m128i t = _mm_and_si128(_mm_srli_epi32(v, 27), c7);
        const __m128i is_3 = _mm_cmpeq_epi32(t, c3);
        const __m128i is_4 = _mm_cmpeq_epi32(t, c4);
        const __m128i is_0 = _mm_cmpeq_epi32(t, zero);
        const __m128i b1 = _mm_and_si128(_mm_or_si128(is_3, is_4), not_const);
        const __m128i b0 = _mm_andnot_si128(_mm_or_si128(is_0, is_3), not_const);
        lo |= static_cast<u32>(_mm_movemask_ps(_mm_castsi128_ps(b0))) << (g * 4);
        hi |= static_cast<u32>(_mm_movemask_ps(_mm_castsi128_ps(b1))) << (g * 4);
    }
    const auto spread = [](u32 x) noexcept -> u64 {
        u64 v = x;
        v = (v | (v << 16)) & 0x0000FFFF0000FFFFULL;
        v = (v | (v << 8)) & 0x00FF00FF00FF00FFULL;
        v = (v | (v << 4)) & 0x0F0F0F0F0F0F0F0FULL;
        v = (v | (v << 2)) & 0x3333333333333333ULL;
        v = (v | (v << 1)) & 0x5555555555555555ULL;
        return v;
    };
    return spread(lo) | (spread(hi) << 1);
#else
    constexpr u32 PACKED_LUT = 0x5794U;
    u64 types = 0;
    for (size_t i = 0; i < Maxwell::NumVertexAttributes; ++i) {
        const u32 hex = attrs[i].hex;
        const u32 mask = (hex & 0x40U) != 0 ? 0U : 3U;
        const u32 t = (hex >> 27) & 7U;
        const u32 type = (PACKED_LUT >> (t * 2U)) & mask;
        types |= static_cast<u64>(type) << (i * 2U);
    }
    return types;
#endif
}

void FixedPipelineState::Refresh(Tegra::Engines::Maxwell3D& maxwell3d, DynamicFeatures& features,
                                 RefreshCache* cache, u8 pdirty) {
    if (!features.precomputed_ready) [[unlikely]] {
        features.InitPrecomputed();
    }
    const Maxwell& regs = maxwell3d.regs;
    const auto topology_ = maxwell3d.draw_manager.draw_state.topology;
    const bool can_collapse_topology_class =
        features.has_extended_dynamic_state && features.has_extended_dynamic_state_2;
    const auto resolved_topology =
        can_collapse_topology_class
            ? TOPOLOGY_CLASS_REPRESENTATIVE_LUT[static_cast<size_t>(topology_)]
            : topology_;

    const u8 shadow_before = [](const auto& dirty) noexcept -> u8 {
        if constexpr (requires { dirty.pipeline_dirty_shadow; }) {
            return dirty.pipeline_dirty_shadow;
        } else {
            return VideoCommon::PipeDirty::All;
        }
    }(maxwell3d.dirty);

    if ((pdirty & VideoCommon::PipeDirty::Core) != 0) {
        driver_id = features.driver_id;
        driver_version = features.driver_version;

        raw1 = features.fixed_features_raw1;
        xfb_enabled.Assign(regs.transform_feedback_enabled != 0);
        ndc_minus_one_to_one.Assign(regs.depth_mode == Maxwell::DepthMode::MinusOneToOne ? 1 : 0);
        polygon_mode.Assign(PackPolygonMode(regs.polygon_mode_front));
        tessellation_primitive.Assign(
            static_cast<u32>(regs.tessellation.params.domain_type.Value()));
        tessellation_spacing.Assign(static_cast<u32>(regs.tessellation.params.spacing.Value()));
        tessellation_clockwise.Assign(regs.tessellation.params.output_primitives.Value() ==
                                      Maxwell::Tessellation::OutputPrimitives::Triangles_CW);
        // The field holds 1..32 points; an unset (0) or oversized register would wrap or truncate.
        patch_control_points_minus_one.Assign(std::clamp<u32>(regs.patch_vertices, 1, 32) - 1);
        topology.Assign(resolved_topology);
        msaa_mode.Assign(regs.anti_alias_samples_mode);
        attachment0_dual_source_blend.Assign(ComputeAttachment0DualSourceBlend(regs) ? 1 : 0);

        raw2 = 0;

        const auto test_func =
            regs.alpha_test_enabled != 0 ? regs.alpha_test_func : Maxwell::ComparisonOp::Always_GL;
        alpha_test_func.Assign(PackComparisonOp(test_func));
        early_z.Assign(regs.mandated_early_z != 0 ? 1 : 0);
        depth_enabled.Assign(regs.zeta_enable != 0 ? 1 : 0);
        depth_format.Assign(static_cast<u32>(regs.zeta.format));
        y_negate.Assign(regs.window_origin.mode != Maxwell::WindowOrigin::Mode::UpperLeft ? 1 : 0);

        const u32 is_last = regs.provoking_vertex == Maxwell::ProvokingVertex::Last ? 1u : 0u;
        const u32 tf_active = regs.transform_feedback_enabled != 0 ? 1u : 0u;
        provoking_vertex_last.Assign(features.provoking_lut[is_last][tf_active]);
        conservative_raster_enable.Assign(regs.conservative_raster_enable != 0 ? 1 : 0);
        smooth_lines.Assign(regs.line_anti_alias_enable != 0 ? 1 : 0);
        alpha_to_coverage_enabled.Assign(
            regs.anti_alias_alpha_control.alpha_to_coverage != 0 ? 1 : 0);
        alpha_to_one_enabled.Assign(regs.anti_alias_alpha_control.alpha_to_one != 0 ? 1 : 0);
        app_stage.Assign(maxwell3d.engine_state);

        // VK_DYNAMIC_STATE_DEPTH_BOUNDS is unconditionally dynamic in Vulkan pipelines, so
        // regs.depth_bounds[0..1] must not perturb the fixed pipeline key.
        depth_bounds_min = 0;
        depth_bounds_max = 0;

        line_stipple_factor = regs.line_stipple_params.factor;
        line_stipple_pattern = regs.line_stipple_params.pattern;

        // The reference is part of the pipeline only while the test compares with it: title 1
        // animates the register with the test off (text fading in and out), which made a new
        // pipeline, translated on the GPU thread, for every value (~84% of its runtime pipelines).
        // Other titles fade with the test on, moving the reference by less than one step of 8-bit
        // alpha per frame. Rounding it to 1/255 keeps those fades to one pipeline per step that
        // the textures can tell apart, instead of one per frame and a new set every run.
        const u32 packed_alpha_test = alpha_test_func.Value();
        alpha_test_ref = packed_alpha_test != PackComparisonOp(Maxwell::ComparisonOp::Never_GL) &&
                                 packed_alpha_test !=
                                     PackComparisonOp(Maxwell::ComparisonOp::Always_GL)
                             ? std::bit_cast<u32>(std::round(regs.alpha_test_ref * 255.0f) / 255.0f)
                             : 0;
        point_size = std::bit_cast<u32>(regs.point_size);
    } else {
        topology.Assign(resolved_topology);
        app_stage.Assign(maxwell3d.engine_state);
        if ((pdirty & VideoCommon::PipeDirty::Blend) != 0) {
            attachment0_dual_source_blend.Assign(ComputeAttachment0DualSourceBlend(regs) ? 1 : 0);
        }
    }

    if ((pdirty & VideoCommon::PipeDirty::ColorFormats) != 0) {
        for (size_t i = 0; i < regs.rt.size(); ++i) {
            color_formats[i] = static_cast<u8>(regs.rt[i].format);
        }
    }

    const bool vi_dirty =
        (pdirty & VideoCommon::PipeDirty::VertexInput) != 0 || maxwell3d.dirty.flags[Dirty::VertexInput];
    if (vi_dirty) {
        if (features.has_dynamic_vertex_input) {
            // Dirty flag will be reset by the command buffer update
            static_assert(sizeof(regs.vertex_attrib_format) ==
                          Maxwell::NumVertexAttributes * sizeof(u32));
            bool updated_incremental = false;
            if (cache != nullptr && cache->has_attrs &&
                (shadow_before & VideoCommon::PipeDirty::VertexInput) == 0 &&
                maxwell3d.dirty.flags[Dirty::VertexInput]) {
                static constexpr size_t attr_bit = Dirty::VertexAttribute0;
                static constexpr size_t attr_word = attr_bit / 64;
                static constexpr size_t attr_shift = attr_bit % 64;
                u32 attr_dirty;
                if constexpr (attr_shift + 32 <= 64) {
                    attr_dirty =
                        static_cast<u32>(maxwell3d.dirty.flags.Word(attr_word) >> attr_shift);
                } else {
                    const u64 lo = maxwell3d.dirty.flags.Word(attr_word) >> attr_shift;
                    const u64 hi = maxwell3d.dirty.flags.Word(attr_word + 1) << (64 - attr_shift);
                    attr_dirty = static_cast<u32>(lo | hi);
                }
                if (attr_dirty != 0 && std::popcount(attr_dirty) <= 4) {
                    constexpr u32 PACKED_LUT = 0x5794U;
                    u64 types = cache->last_attr_types;
                    for (u32 m = attr_dirty; m != 0; m &= m - 1) {
                        const size_t i = static_cast<size_t>(std::countr_zero(m));
                        const u32 hex = regs.vertex_attrib_format[i].hex;
                        cache->last_attrs[i] = hex;
                        const u32 mask = (hex & 0x40U) != 0 ? 0U : 3U;
                        const u32 t = (hex >> 27) & 7U;
                        const u32 type = (PACKED_LUT >> (t * 2U)) & mask;
                        const u32 shift = static_cast<u32>(i * 2U);
                        types = (types & ~(u64{3} << shift)) | (u64{type} << shift);
                    }
                    cache->last_attr_types = types;
                    attribute_types = types;
                    updated_incremental = true;
                }
            }
            if (!updated_incremental) {
                if (cache != nullptr && cache->has_attrs &&
                    std::memcmp(cache->last_attrs.data(), regs.vertex_attrib_format.data(),
                                sizeof(cache->last_attrs)) == 0) [[likely]] {
                    attribute_types = cache->last_attr_types;
                } else {
                    attribute_types = DynamicAttributeTypes(regs);
                    if (cache != nullptr) {
                        std::memcpy(cache->last_attrs.data(), regs.vertex_attrib_format.data(),
                                    sizeof(cache->last_attrs));
                        cache->last_attr_types = attribute_types;
                        cache->has_attrs = true;
                    }
                }
            }
        } else {
            maxwell3d.dirty.flags[Dirty::VertexInput] = false;
            enabled_divisors = 0;
            for (size_t index = 0; index < Maxwell::NumVertexArrays; ++index) {
                const bool is_enabled = regs.vertex_stream_instances.IsInstancingEnabled(index);
                binding_divisors[index] = is_enabled ? regs.vertex_streams[index].frequency : 0;
                enabled_divisors |= (is_enabled ? u64{1} : 0) << index;
            }
            for (size_t index = 0; index < Maxwell::NumVertexAttributes; ++index) {
                const auto& input = regs.vertex_attrib_format[index];
                auto& attribute = attributes[index];
                attribute.raw = 0;
                attribute.enabled.Assign(input.constant ? 0 : 1);
                attribute.buffer.Assign(input.buffer);
                attribute.offset.Assign(input.offset);
                attribute.type.Assign(static_cast<u32>(input.type.Value()));
                attribute.size.Assign(static_cast<u32>(input.size.Value()));
            }
        }
    }
    if ((pdirty & VideoCommon::PipeDirty::ViewportSwizzles) != 0 ||
        maxwell3d.dirty.flags[Dirty::ViewportSwizzles]) {
        maxwell3d.dirty.flags[Dirty::ViewportSwizzles] = false;
        const auto& transform = regs.viewport_transform;
        std::ranges::transform(transform, viewport_swizzles.begin(), [](const auto& viewport) {
            return static_cast<u16>(viewport.swizzle.raw);
        });
    }
    if ((pdirty & VideoCommon::PipeDirty::DynState) != 0) {
        dynamic_state.raw1 = 0;
        dynamic_state.raw2 = 0;
        if (!extended_dynamic_state) {
            dynamic_state.Refresh(regs);
            std::ranges::transform(regs.vertex_streams, vertex_strides.begin(),
                                   [](const auto& array) {
                                       return static_cast<u16>(array.stride.Value());
                                   });
        }
        if (!extended_dynamic_state_2_logic_op) {
            dynamic_state.Refresh2(regs, topology_, extended_dynamic_state_2);
        }
    } else if (!extended_dynamic_state_2) {
        dynamic_state.Refresh2(regs, topology_, false);
    }
    if (!extended_dynamic_state_3_blend && (pdirty & VideoCommon::PipeDirty::Blend) != 0) {
        // Always validated against raw guest blend registers (never gated solely on
        // Dirty::Blending: native Switch 2 paths can write blend registers without raising it).
        maxwell3d.dirty.flags[Dirty::Blending] = false;
        static_assert(Maxwell::NumRenderTargets == 8);
        static_assert(sizeof(regs.blend.enable) == 32);
        static_assert(sizeof(regs.color_mask) == 32);
        const bool color_write_dyn = features.has_color_write_enable;
        const bool color_mask_common = regs.color_mask_common != 0;
        const bool blend_per_target = regs.blend_per_target_enabled != 0;
        const bool iterated_squashed =
            !blend_per_target && regs.iterated_blend.enable != 0 &&
            static_cast<bool>(Settings::values.use_squashed_iterated_blend);
        const u32 blend_ctrl = (color_mask_common ? 1U : 0U) | (blend_per_target ? 2U : 0U) |
                               (iterated_squashed ? 4U : 0U) | (color_write_dyn ? 8U : 0U);
        const auto pack_raw_blend = [](const auto& src) noexcept -> RefreshCache::RawBlend {
            return {
                static_cast<u32>(src.color_op),     static_cast<u32>(src.alpha_op),
                static_cast<u32>(src.color_source), static_cast<u32>(src.color_dest),
                static_cast<u32>(src.alpha_source), static_cast<u32>(src.alpha_dest),
            };
        };
        bool mru_hit = false;
        if (cache != nullptr && cache->has_blend_mru && cache->last_blend_ctrl == blend_ctrl)
            [[likely]] {
            bool raw_match = false;
#if defined(__AVX2__)
            const __m256i cur_en =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(regs.blend.enable));
            const __m256i prev_en = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(cache->last_blend_enable.data()));
            __m256i diff = _mm256_xor_si256(cur_en, prev_en);
            if (!color_mask_common) {
                const __m256i cur_cm =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(regs.color_mask.data()));
                const __m256i prev_cm = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(cache->last_color_mask.data()));
                diff = _mm256_or_si256(diff, _mm256_xor_si256(cur_cm, prev_cm));
                raw_match = _mm256_testz_si256(diff, diff) != 0;
            } else {
                raw_match = _mm256_testz_si256(diff, diff) != 0 &&
                            regs.color_mask[0].raw == cache->last_color_mask[0];
            }
#else
            raw_match = std::memcmp(regs.blend.enable, cache->last_blend_enable.data(),
                                    sizeof(cache->last_blend_enable)) == 0 &&
                        (color_mask_common
                             ? (regs.color_mask[0].raw == cache->last_color_mask[0])
                             : (std::memcmp(regs.color_mask.data(), cache->last_color_mask.data(),
                                            sizeof(cache->last_color_mask)) == 0));
#endif
            if (raw_match) [[likely]] {
                const u32 prev_mask = cache->last_blend_enable_mask;
                if (prev_mask == 0 || iterated_squashed) {
                    attachments = cache->last_blend_attachments;
                    mru_hit = true;
                } else if (!blend_per_target) {
                    if (pack_raw_blend(regs.blend) == cache->last_common_blend) [[likely]] {
                        attachments = cache->last_blend_attachments;
                        mru_hit = true;
                    }
                } else {
                    bool match = true;
                    for (u32 mask = prev_mask; mask != 0; mask &= mask - 1) {
                        const size_t idx = static_cast<size_t>(std::countr_zero(mask));
                        if (pack_raw_blend(regs.blend_per_target[idx]) !=
                            cache->last_per_target_blend[idx]) {
                            match = false;
                            break;
                        }
                    }
                    if (match) [[likely]] {
                        attachments = cache->last_blend_attachments;
                        mru_hit = true;
                    }
                }
            }
        }
        if (!mru_hit) {
            bool reused_blend = false;
            u32 blend_enable_mask = 0;
            u32 color_mask_bits = 0;
            u32 blend_flags = 0;
            RefreshCache::RawBlend raw_common{};
            std::array<RefreshCache::RawBlend, Maxwell::NumRenderTargets> raw_per_target{};
            if (cache != nullptr) {
#if defined(__AVX2__)
                const __m256i en_vec =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(regs.blend.enable));
                const __m256i is_zero = _mm256_cmpeq_epi32(en_vec, _mm256_setzero_si256());
                blend_enable_mask =
                    static_cast<u32>(~_mm256_movemask_ps(_mm256_castsi256_ps(is_zero))) & 0xFFU;
#else
                for (size_t i = 0; i < Maxwell::NumRenderTargets; ++i) {
                    blend_enable_mask |= (regs.blend.enable[i] ? 1U : 0U) << i;
                }
#endif
                if (color_mask_common) {
                    const auto& m = regs.color_mask[0];
                    const u32 nibble = (m.R ? 1U : 0U) | (m.G ? 2U : 0U) | (m.B ? 4U : 0U) |
                                       (m.A ? 8U : 0U);
                    color_mask_bits = nibble * 0x11111111U;
                } else {
                    for (size_t i = 0; i < Maxwell::NumRenderTargets; ++i) {
                        const auto& m = regs.color_mask[i];
                        const u32 nibble = (m.R ? 1U : 0U) | (m.G ? 2U : 0U) | (m.B ? 4U : 0U) |
                                           (m.A ? 8U : 0U);
                        color_mask_bits |= nibble << (i * 4);
                    }
                }
                blend_flags = 1U | (color_write_dyn ? 2U : 0U) |
                              (blend_enable_mask != 0
                                   ? ((blend_per_target ? 4U : 0U) | (iterated_squashed ? 8U : 0U))
                                   : 0U);
                const bool compare_raw = blend_enable_mask != 0 && !iterated_squashed;
                if (compare_raw) {
                    if (!blend_per_target) {
                        raw_common = pack_raw_blend(regs.blend);
                    } else {
                        for (u32 mask = blend_enable_mask; mask != 0; mask &= mask - 1) {
                            const size_t idx = static_cast<size_t>(std::countr_zero(mask));
                            raw_per_target[idx] = pack_raw_blend(regs.blend_per_target[idx]);
                        }
                    }
                }
                const size_t count = cache->blend_count;
                for (size_t entry = 0; entry < count; ++entry) {
                    const auto& meta = cache->blend_meta[entry];
                    if (meta.blend_enable_mask != blend_enable_mask ||
                        meta.color_mask_bits != color_mask_bits || meta.flags != blend_flags) {
                        continue;
                    }
                    const auto& payload = cache->blend_payloads[entry];
                    bool matched_entry = false;
                    if (!compare_raw) {
                        matched_entry = true;
                    } else if (!blend_per_target) {
                        matched_entry = payload.common_blend == raw_common;
                    } else {
                        matched_entry = true;
                        for (u32 mask = blend_enable_mask; mask != 0; mask &= mask - 1) {
                            const size_t idx = static_cast<size_t>(std::countr_zero(mask));
                            if (payload.per_target_blend[idx] != raw_per_target[idx]) {
                                matched_entry = false;
                                break;
                            }
                        }
                    }
                    if (matched_entry) {
                        attachments = payload.attachments;
                        if (entry != 0) {
                            std::swap(cache->blend_meta[0], cache->blend_meta[entry]);
                            std::swap(cache->blend_payloads[0], cache->blend_payloads[entry]);
                        }
                        reused_blend = true;
                        break;
                    }
                }
            }
            if (!reused_blend) {
                for (size_t index = 0; index < attachments.size(); ++index) {
                    attachments[index].Refresh(regs, index);
                    auto& attachment = attachments[index];
                    if (color_write_dyn && (attachment.raw & 0xFU) == 0) {
                        attachment.raw |= 0xFU;
                    }
                }
                if (cache != nullptr) {
                    size_t slot;
                    if (cache->blend_count < RefreshCache::BLEND_CACHE_SIZE) {
                        slot = cache->blend_count++;
                    } else {
                        slot = cache->blend_victim;
                        cache->blend_victim =
                            static_cast<u8>((slot + 1) & (RefreshCache::BLEND_CACHE_SIZE - 1));
                    }
                    cache->blend_meta[slot] = RefreshCache::BlendMeta{
                        .blend_enable_mask = blend_enable_mask,
                        .color_mask_bits = color_mask_bits,
                        .flags = blend_flags,
                    };
                    auto& payload = cache->blend_payloads[slot];
                    if (blend_enable_mask != 0 && !iterated_squashed) {
                        if (!blend_per_target) {
                            payload.common_blend = raw_common;
                        } else {
                            for (u32 mask = blend_enable_mask; mask != 0; mask &= mask - 1) {
                                const size_t idx = static_cast<size_t>(std::countr_zero(mask));
                                payload.per_target_blend[idx] = raw_per_target[idx];
                            }
                        }
                    }
                    payload.attachments = attachments;
                }
            }
            if (cache != nullptr) {
                cache->has_blend_mru = true;
                cache->last_blend_ctrl = blend_ctrl;
                cache->last_blend_enable_mask = blend_enable_mask;
                std::memcpy(cache->last_blend_enable.data(), regs.blend.enable,
                            sizeof(cache->last_blend_enable));
                if (color_mask_common) {
                    cache->last_color_mask[0] = regs.color_mask[0].raw;
                } else {
                    std::memcpy(cache->last_color_mask.data(), regs.color_mask.data(),
                                sizeof(cache->last_color_mask));
                }
                if (blend_enable_mask != 0 && !iterated_squashed) {
                    if (!blend_per_target) {
                        cache->last_common_blend = raw_common;
                    } else {
                        for (u32 mask = blend_enable_mask; mask != 0; mask &= mask - 1) {
                            const size_t idx = static_cast<size_t>(std::countr_zero(mask));
                            cache->last_per_target_blend[idx] = raw_per_target[idx];
                        }
                    }
                }
                cache->last_blend_attachments = attachments;
            }
        }
    }
    if ((pdirty & VideoCommon::PipeDirty::DynState) != 0 &&
        (!features.has_dynamic_state3_logic_op_enable ||
         !features.has_dynamic_state3_depth_clamp_enable ||
         !features.has_dynamic_state3_line_stipple_enable)) {
        dynamic_state.Refresh3(regs, features);
    }
    if ((pdirty & VideoCommon::PipeDirty::Core) != 0 && xfb_enabled) {
        RefreshXfbState(xfb_state, regs);
    }
    if (!dynamic_vertex_input && features.has_static_vertex_repack &&
        ((pdirty & (VideoCommon::PipeDirty::VertexInput | VideoCommon::PipeDirty::DynState)) != 0 ||
         maxwell3d.dirty.flags[VideoCommon::Dirty::VertexBuffers])) {
        const u32 repack_mask = VertexRepackMask(regs);
        // Refresh from guest values even when only the stride changed: offsets must not accumulate.
        for (size_t index = 0; index < attributes.size(); ++index) {
            const auto& input = regs.vertex_attrib_format[index];
            attributes[index].offset.Assign(RepackedVertexOffset(repack_mask, input.buffer, input.offset));
        }
        for (u32 binding = 0; binding < vertex_strides.size(); ++binding) {
            vertex_strides[binding] = static_cast<u16>(RepackedVertexStride(
                repack_mask, binding, regs.vertex_streams[binding].stride));
        }
    }
    maxwell3d.dirty.flags[VideoCommon::Dirty::PipelineKeyCore] = false;
    [](auto& dirty) noexcept {
        if constexpr (requires { dirty.pipeline_dirty_shadow; }) {
            dirty.pipeline_dirty_shadow = 0;
        }
    }(maxwell3d.dirty);
}

void FixedPipelineState::BlendingAttachment::Refresh(const Maxwell& regs, size_t index) {
    const auto& mask = regs.color_mask[regs.color_mask_common ? 0 : index];

    BlendingAttachment packed{};
    packed.raw = 0;
    packed.mask_r.Assign(mask.R);
    packed.mask_g.Assign(mask.G);
    packed.mask_b.Assign(mask.B);
    packed.mask_a.Assign(mask.A);

    if (!regs.blend.enable[index]) {
        raw = packed.raw;
        return;
    }

    const auto setup_blend = [&]<typename T>(const T& src) {
        packed.equation_rgb.Assign(PackBlendEquation(src.color_op));
        packed.equation_a.Assign(PackBlendEquation(src.alpha_op));
        packed.factor_source_rgb.Assign(PackBlendFactor(src.color_source));
        packed.factor_dest_rgb.Assign(PackBlendFactor(src.color_dest));
        packed.factor_source_a.Assign(PackBlendFactor(src.alpha_source));
        packed.factor_dest_a.Assign(PackBlendFactor(src.alpha_dest));
        packed.enable.Assign(1);
    };

    if (!regs.blend_per_target_enabled) {
        // Temporary workaround for games that use iterated blending
        // even when dynamic blending is off so overrides work with EDS = 0 as well
        if (regs.iterated_blend.enable && Settings::values.use_squashed_iterated_blend) {
            packed.equation_rgb.Assign(PackBlendEquation(Maxwell::Blend::Equation::Add_GL));
            packed.equation_a.Assign(PackBlendEquation(Maxwell::Blend::Equation::Add_GL));
            packed.factor_source_rgb.Assign(PackBlendFactor(Maxwell::Blend::Factor::One_GL));
            packed.factor_dest_rgb.Assign(PackBlendFactor(Maxwell::Blend::Factor::One_GL));
            packed.factor_source_a.Assign(
                PackBlendFactor(Maxwell::Blend::Factor::OneMinusSourceColor_GL));
            packed.factor_dest_a.Assign(PackBlendFactor(Maxwell::Blend::Factor::Zero_GL));
            packed.enable.Assign(1);
            raw = packed.raw;
            return;
        }
        setup_blend(regs.blend);
        raw = packed.raw;
        return;
    }
    setup_blend(regs.blend_per_target[index]);
    raw = packed.raw;
}

void FixedPipelineState::DynamicState::Refresh(const Maxwell& regs) {
    u32 packed_front_face = PackFrontFace(regs.gl_front_face);
    if (regs.window_origin.flip_y != 0) {
        // Flip front face
        packed_front_face = 1 - packed_front_face;
    }

    front.action_stencil_fail.Assign(PackStencilOp(regs.stencil_front_op.fail));
    front.action_depth_fail.Assign(PackStencilOp(regs.stencil_front_op.zfail));
    front.action_depth_pass.Assign(PackStencilOp(regs.stencil_front_op.zpass));
    front.test_func.Assign(PackComparisonOp(regs.stencil_front_op.func));
    if (regs.stencil_two_side_enable) {
        back.action_stencil_fail.Assign(PackStencilOp(regs.stencil_back_op.fail));
        back.action_depth_fail.Assign(PackStencilOp(regs.stencil_back_op.zfail));
        back.action_depth_pass.Assign(PackStencilOp(regs.stencil_back_op.zpass));
        back.test_func.Assign(PackComparisonOp(regs.stencil_back_op.func));
    } else {
        back.action_stencil_fail.Assign(front.action_stencil_fail);
        back.action_depth_fail.Assign(front.action_depth_fail);
        back.action_depth_pass.Assign(front.action_depth_pass);
        back.test_func.Assign(front.test_func);
    }
    stencil_enable.Assign(regs.stencil_enable);
    depth_write_enable.Assign(regs.depth_write_enabled);
    depth_bounds_enable.Assign(regs.depth_bounds_enable);
    depth_test_enable.Assign(regs.depth_test_enable);
    front_face.Assign(packed_front_face);
    depth_test_func.Assign(PackComparisonOp(regs.depth_test_func));
    cull_face.Assign(PackCullFace(regs.gl_cull_face));
    cull_enable.Assign(regs.gl_cull_test_enabled != 0 ? 1 : 0);
}

void FixedPipelineState::DynamicState::Refresh2(const Maxwell& regs,
                                                Maxwell::PrimitiveTopology topology_,
                                                bool base_features_supported) {
    logic_op.Assign(PackLogicOp(regs.logic_op.op));

    if (base_features_supported) {
        return;
    }

    const std::array enabled_lut{
        regs.polygon_offset_point_enable,
        regs.polygon_offset_line_enable,
        regs.polygon_offset_fill_enable,
    };
    const u32 topology_index = static_cast<u32>(topology_);

    rasterize_enable.Assign(regs.rasterize_enable != 0 ? 1 : 0);
    primitive_restart_enable.Assign(regs.primitive_restart.enabled != 0 ? 1 : 0);
    depth_bias_enable.Assign(enabled_lut[POLYGON_OFFSET_ENABLE_LUT[topology_index]] != 0 ? 1 : 0);
}

void FixedPipelineState::DynamicState::Refresh3(const Maxwell& regs,
                                                const DynamicFeatures& features) {
    if (!features.has_dynamic_state3_logic_op_enable) {
        logic_op_enable.Assign(regs.logic_op.enable != 0 ? 1 : 0);
    }
    if (!features.has_dynamic_state3_depth_clamp_enable) {
        depth_clamp_disabled.Assign(regs.viewport_clip_control.geometry_clip ==
                                        Maxwell::ViewportClipControl::GeometryClip::Passthrough ||
                                    regs.viewport_clip_control.geometry_clip ==
                                        Maxwell::ViewportClipControl::GeometryClip::FrustumXYZ ||
                                    regs.viewport_clip_control.geometry_clip ==
                                        Maxwell::ViewportClipControl::GeometryClip::FrustumZ);
    }
    if (!features.has_dynamic_state3_line_stipple_enable) {
        line_stipple_enable.Assign(regs.line_stipple_enable);
    }
}

size_t FixedPipelineState::Hash() const noexcept {
    const u64 hash = Common::CityHash64(reinterpret_cast<const char*>(this), Size());
    return static_cast<size_t>(hash);
}

bool FixedPipelineState::operator==(const FixedPipelineState& rhs) const noexcept {
    return raw1 == rhs.raw1 && raw2 == rhs.raw2 && std::memcmp(this, &rhs, Size()) == 0;
}

u32 FixedPipelineState::PackComparisonOp(Maxwell::ComparisonOp op) noexcept {
    // OpenGL enums go from 0x200 to 0x207 and the others from 1 to 8
    // If we subtract 0x200 to OpenGL enums and 1 to the others we get a 0-7 range.
    // Perfect for a hash.
    const u32 value = static_cast<u32>(op);
    return value - (value >= 0x200 ? 0x200 : 1);
}

Maxwell::ComparisonOp FixedPipelineState::UnpackComparisonOp(u32 packed) noexcept {
    // Read PackComparisonOp for the logic behind this.
    return static_cast<Maxwell::ComparisonOp>(packed + 1);
}

u32 FixedPipelineState::PackStencilOp(Maxwell::StencilOp::Op op) noexcept {
    switch (op) {
    case Maxwell::StencilOp::Op::Keep_D3D:
    case Maxwell::StencilOp::Op::Keep_GL:
        return 0;
    case Maxwell::StencilOp::Op::Zero_D3D:
    case Maxwell::StencilOp::Op::Zero_GL:
        return 1;
    case Maxwell::StencilOp::Op::Replace_D3D:
    case Maxwell::StencilOp::Op::Replace_GL:
        return 2;
    case Maxwell::StencilOp::Op::IncrSaturate_D3D:
    case Maxwell::StencilOp::Op::IncrSaturate_GL:
        return 3;
    case Maxwell::StencilOp::Op::DecrSaturate_D3D:
    case Maxwell::StencilOp::Op::DecrSaturate_GL:
        return 4;
    case Maxwell::StencilOp::Op::Invert_D3D:
    case Maxwell::StencilOp::Op::Invert_GL:
        return 5;
    case Maxwell::StencilOp::Op::Incr_D3D:
    case Maxwell::StencilOp::Op::Incr_GL:
        return 6;
    case Maxwell::StencilOp::Op::Decr_D3D:
    case Maxwell::StencilOp::Op::Decr_GL:
        return 7;
    }
    return 0;
}

Maxwell::StencilOp::Op FixedPipelineState::UnpackStencilOp(u32 packed) noexcept {
    static constexpr std::array LUT = {
        Maxwell::StencilOp::Op::Keep_D3D,         Maxwell::StencilOp::Op::Zero_D3D,
        Maxwell::StencilOp::Op::Replace_D3D,      Maxwell::StencilOp::Op::IncrSaturate_D3D,
        Maxwell::StencilOp::Op::DecrSaturate_D3D, Maxwell::StencilOp::Op::Invert_D3D,
        Maxwell::StencilOp::Op::Incr_D3D,         Maxwell::StencilOp::Op::Decr_D3D};
    return LUT[packed];
}

u32 FixedPipelineState::PackCullFace(Maxwell::CullFace cull) noexcept {
    // FrontAndBack is 0x408, by subtracting 0x406 in it we get 2.
    // Individual cull faces are in 0x404 and 0x405, subtracting 0x404 we get 0 and 1.
    const u32 value = static_cast<u32>(cull);
    return value - (value == 0x408 ? 0x406 : 0x404);
}

Maxwell::CullFace FixedPipelineState::UnpackCullFace(u32 packed) noexcept {
    static constexpr std::array LUT = {Maxwell::CullFace::Front, Maxwell::CullFace::Back,
                                       Maxwell::CullFace::FrontAndBack};
    return LUT[packed];
}

u32 FixedPipelineState::PackFrontFace(Maxwell::FrontFace face) noexcept {
    return static_cast<u32>(face) - 0x900;
}

Maxwell::FrontFace FixedPipelineState::UnpackFrontFace(u32 packed) noexcept {
    return static_cast<Maxwell::FrontFace>(packed + 0x900);
}

u32 FixedPipelineState::PackPolygonMode(Maxwell::PolygonMode mode) noexcept {
    return static_cast<u32>(mode) - 0x1B00;
}

Maxwell::PolygonMode FixedPipelineState::UnpackPolygonMode(u32 packed) noexcept {
    return static_cast<Maxwell::PolygonMode>(packed + 0x1B00);
}

u32 FixedPipelineState::PackLogicOp(Maxwell::LogicOp::Op op) noexcept {
    return static_cast<u32>(op) - 0x1500;
}

Maxwell::LogicOp::Op FixedPipelineState::UnpackLogicOp(u32 packed) noexcept {
    return static_cast<Maxwell::LogicOp::Op>(packed + 0x1500);
}

u32 FixedPipelineState::PackBlendEquation(Maxwell::Blend::Equation equation) noexcept {
    const u32 v = static_cast<u32>(equation);
    if (v >= 1U && v <= 5U) {
        return v - 1U;
    }
    if (v >= 0x8006U && v <= 0x800BU) {
        static constexpr std::array<u8, 6> GL_LUT{0, 3, 4, 0, 1, 2};
        return GL_LUT[v - 0x8006U];
    }
    return 0;
}

Maxwell::Blend::Equation FixedPipelineState::UnpackBlendEquation(u32 packed) noexcept {
    static constexpr std::array LUT = {
        Maxwell::Blend::Equation::Add_D3D, Maxwell::Blend::Equation::Subtract_D3D,
        Maxwell::Blend::Equation::ReverseSubtract_D3D, Maxwell::Blend::Equation::Min_D3D,
        Maxwell::Blend::Equation::Max_D3D};
    return LUT[packed];
}

u32 FixedPipelineState::PackBlendFactor(Maxwell::Blend::Factor factor) noexcept {
    const u32 v = static_cast<u32>(factor);
    if (v >= 0x1U && v <= 0x13U) {
        static constexpr std::array<u8, 19> D3D_LUT{
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 17, 18, 15, 16, 11, 12, 13, 14,
        };
        return D3D_LUT[v - 0x1U];
    }
    if (v >= 0x4300U && v <= 0x4308U) {
        return (v - 0x4300U) + 2U;
    }
    if (v == 0x4000U || v == 0x4001U) {
        return v - 0x4000U;
    }
    if (v >= 0xC001U && v <= 0xC004U) {
        return (v - 0xC001U) + 15U;
    }
    if (v >= 0xC900U && v <= 0xC903U) {
        return (v - 0xC900U) + 11U;
    }
    UNIMPLEMENTED_MSG("Unknown blend factor {}", v);
    return 0;
}

Maxwell::Blend::Factor FixedPipelineState::UnpackBlendFactor(u32 packed) noexcept {
    static constexpr std::array LUT = {
        Maxwell::Blend::Factor::Zero_D3D,
        Maxwell::Blend::Factor::One_D3D,
        Maxwell::Blend::Factor::SourceColor_D3D,
        Maxwell::Blend::Factor::OneMinusSourceColor_D3D,
        Maxwell::Blend::Factor::SourceAlpha_D3D,
        Maxwell::Blend::Factor::OneMinusSourceAlpha_D3D,
        Maxwell::Blend::Factor::DestAlpha_D3D,
        Maxwell::Blend::Factor::OneMinusDestAlpha_D3D,
        Maxwell::Blend::Factor::DestColor_D3D,
        Maxwell::Blend::Factor::OneMinusDestColor_D3D,
        Maxwell::Blend::Factor::SourceAlphaSaturate_D3D,
        Maxwell::Blend::Factor::Source1Color_D3D,
        Maxwell::Blend::Factor::OneMinusSource1Color_D3D,
        Maxwell::Blend::Factor::Source1Alpha_D3D,
        Maxwell::Blend::Factor::OneMinusSource1Alpha_D3D,
        Maxwell::Blend::Factor::BlendFactor_D3D,
        Maxwell::Blend::Factor::OneMinusBlendFactor_D3D,
        Maxwell::Blend::Factor::BothSourceAlpha_D3D,
        Maxwell::Blend::Factor::OneMinusBothSourceAlpha_D3D,
    };
    ASSERT(packed < LUT.size());
    return LUT[packed];
}

} // namespace Vulkan
