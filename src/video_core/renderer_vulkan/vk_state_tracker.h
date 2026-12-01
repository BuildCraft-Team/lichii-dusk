// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <cstddef>
#include <limits>

#include "common/common_types.h"
#include "video_core/dirty_flags.h"
#include "video_core/engines/maxwell_3d.h"

namespace Tegra {
namespace Control {
struct ChannelState;
}
} // namespace Tegra

namespace Vulkan {

namespace Dirty {

enum : u8 {
    First = VideoCommon::Dirty::LastCommonEntry,

    VertexInput,
    VertexAttribute0,
    VertexAttribute31 = VertexAttribute0 + 31,
    VertexBinding0,
    VertexBinding31 = VertexBinding0 + 31,

    Viewports,
    Viewport0,
    Viewport15 = Viewport0 + 15,
    ViewportAll,
    Scissors,
    Scissor0,
    Scissor15 = Scissor0 + 15,
    ScissorAll,
    DepthBias,
    BlendConstants,
    DepthBounds,
    StencilProperties,
    StencilReference,
    StencilWriteMask,
    StencilCompare,
    LineWidth,

    CullMode,
    DepthBoundsEnable,
    DepthTestEnable,
    DepthWriteEnable,
    DepthCompareOp,
    FrontFace,
    StencilOp,
    StencilTestEnable,
    PrimitiveRestartEnable,
    RasterizerDiscardEnable,
    ConservativeRasterizationMode,
    LineRasterizationMode,
    LineStippleEnable,
    LineStippleParams,
    DepthBiasEnable,
    StateEnable,
    LogicOp,
    LogicOpEnable,
    DepthClampEnable,
    AlphaToCoverageEnable,
    AlphaToOneEnable,

    Blending,
    BlendEnable,
    BlendEquations,
    ColorMask,
    ViewportSwizzles,

    Last,
};
static_assert(Last <= (std::numeric_limits<u8>::max)());

} // namespace Dirty

class StateTracker {
    using Maxwell = Tegra::Engines::Maxwell3D::Regs;

public:
    explicit StateTracker();

    void InvalidateCommandBufferState() {
        (*flags) |= invalidation_flags;
        *pipeline_dirty_shadow |= VideoCommon::PipeDirty::All;
        current_topology = INVALID_TOPOLOGY;
        stencil_reset = true;
    }

    void InvalidateInputState() {
        (*flags)[Dirty::VertexInput] = true;
        (*flags)[VideoCommon::Dirty::VertexBuffers] = true;
        (*flags)[Dirty::PrimitiveRestartEnable] = true;
        *pipeline_dirty_shadow |=
            VideoCommon::PipeDirty::VertexInput | VideoCommon::PipeDirty::DynState;
        for (std::size_t index = VideoCommon::Dirty::VertexBuffer0;
             index <= VideoCommon::Dirty::VertexBuffer31; ++index) {
            (*flags)[index] = true;
        }
        for (std::size_t index = Dirty::VertexAttribute0; index <= Dirty::VertexAttribute31;
             ++index) {
            (*flags)[index] = true;
        }
        for (std::size_t index = Dirty::VertexBinding0; index <= Dirty::VertexBinding31; ++index) {
            (*flags)[index] = true;
        }
        current_topology = INVALID_TOPOLOGY;
    }

    void InvalidateViewports() {
        (*flags)[Dirty::Viewports] = true;
        (*flags)[Dirty::ViewportAll] = true;
    }

    void InvalidateScissors() {
        (*flags)[Dirty::Scissors] = true;
        (*flags)[Dirty::ScissorAll] = true;
    }

    void InvalidateStateEnableFlag() {
        (*flags)[Dirty::StateEnable] = true;
        *pipeline_dirty_shadow |=
            VideoCommon::PipeDirty::Core | VideoCommon::PipeDirty::DynState;
    }

    bool TouchViewports() {
        const bool dirty_viewports = Exchange(Dirty::Viewports, false);
        const bool rescale_viewports = Exchange(VideoCommon::Dirty::RescaleViewports, false);
        return dirty_viewports || rescale_viewports;
    }

    bool TouchScissors() {
        const bool dirty_scissors = Exchange(Dirty::Scissors, false);
        const bool rescale_scissors = Exchange(VideoCommon::Dirty::RescaleScissors, false);
        return dirty_scissors || rescale_scissors;
    }

    bool TouchDepthBias() {
        return Exchange(Dirty::DepthBias, false) ||
               Exchange(VideoCommon::Dirty::DepthBiasGlobal, false);
    }

    bool TouchBlendConstants() {
        return Exchange(Dirty::BlendConstants, false);
    }

    bool TouchDepthBounds() {
        return ExchangePipeDirty(Dirty::DepthBounds, VideoCommon::PipeDirty::Core);
    }

    bool TouchStencilProperties() {
        return Exchange(Dirty::StencilProperties, false);
    }

    bool TouchStencilReference() {
        return Exchange(Dirty::StencilReference, false);
    }

    bool TouchStencilWriteMask() {
        return Exchange(Dirty::StencilWriteMask, false);
    }

    bool TouchStencilCompare() {
        return Exchange(Dirty::StencilCompare, false);
    }

    template <typename T>
    bool ExchangeCheck(T& old_value, T new_value) {
        bool result = old_value != new_value;
        old_value = new_value;
        return result;
    }

    bool TouchStencilSide(bool two_sided_stencil_new) {
        return ExchangeCheck(two_sided_stencil, two_sided_stencil_new) || stencil_reset;
    }

    bool CheckStencilReferenceFront(u32 new_value) {
        return ExchangeCheck(front.ref, new_value) || stencil_reset;
    }

    bool CheckStencilReferenceBack(u32 new_value) {
        return ExchangeCheck(back.ref, new_value) || stencil_reset;
    }

    bool CheckStencilWriteMaskFront(u32 new_value) {
        return ExchangeCheck(front.write_mask, new_value) || stencil_reset;
    }

    bool CheckStencilWriteMaskBack(u32 new_value) {
        return ExchangeCheck(back.write_mask, new_value) || stencil_reset;
    }

    bool CheckStencilCompareMaskFront(u32 new_value) {
        return ExchangeCheck(front.compare_mask, new_value) || stencil_reset;
    }

    bool CheckStencilCompareMaskBack(u32 new_value) {
        return ExchangeCheck(back.compare_mask, new_value) || stencil_reset;
    }

    void ClearStencilReset() {
        stencil_reset = false;
    }

    bool TouchLineWidth() const {
        return Exchange(Dirty::LineWidth, false);
    }

    bool TouchCullMode() {
        return ExchangePipeDirty(Dirty::CullMode, VideoCommon::PipeDirty::DynState);
    }

    bool TouchStateEnable() {
        return ExchangePipeDirty(Dirty::StateEnable,
                                 VideoCommon::PipeDirty::Core | VideoCommon::PipeDirty::DynState);
    }

    bool TouchDepthBoundsTestEnable() {
        return ExchangePipeDirty(Dirty::DepthBoundsEnable, VideoCommon::PipeDirty::DynState);
    }

    bool TouchDepthTestEnable() {
        return ExchangePipeDirty(Dirty::DepthTestEnable, VideoCommon::PipeDirty::DynState);
    }

    bool TouchDepthWriteEnable() {
        return ExchangePipeDirty(Dirty::DepthWriteEnable, VideoCommon::PipeDirty::DynState);
    }

    bool TouchPrimitiveRestartEnable() {
        return ExchangePipeDirty(Dirty::PrimitiveRestartEnable, VideoCommon::PipeDirty::DynState);
    }

    bool TouchRasterizerDiscardEnable() {
        return ExchangePipeDirty(Dirty::RasterizerDiscardEnable, VideoCommon::PipeDirty::DynState);
    }

    bool TouchConservativeRasterizationMode() {
        return ExchangePipeDirty(Dirty::ConservativeRasterizationMode,
                                 VideoCommon::PipeDirty::Core);
    }

    bool TouchLineStippleEnable() {
        return ExchangePipeDirty(Dirty::LineStippleEnable, VideoCommon::PipeDirty::DynState);
    }

    bool TouchLineStipple() {
        return ExchangePipeDirty(Dirty::LineStippleParams, VideoCommon::PipeDirty::Core);
    }

    bool TouchDepthBiasEnable() {
        return ExchangePipeDirty(Dirty::DepthBiasEnable, VideoCommon::PipeDirty::DynState);
    }

    bool TouchLogicOpEnable() {
        return ExchangePipeDirty(Dirty::LogicOpEnable, VideoCommon::PipeDirty::DynState);
    }

    bool TouchDepthClampEnable() {
        return ExchangePipeDirty(Dirty::DepthClampEnable, VideoCommon::PipeDirty::DynState);
    }

    bool TouchAlphaToCoverageEnable() {
        return ExchangePipeDirty(Dirty::AlphaToCoverageEnable, VideoCommon::PipeDirty::Core);
    }

    bool TouchAlphaToOneEnable() {
        return ExchangePipeDirty(Dirty::AlphaToOneEnable, VideoCommon::PipeDirty::Core);
    }

    bool TouchDepthCompareOp() {
        return ExchangePipeDirty(Dirty::DepthCompareOp, VideoCommon::PipeDirty::DynState);
    }

    bool TouchFrontFace() {
        return ExchangePipeDirty(Dirty::FrontFace,
                                 VideoCommon::PipeDirty::Core | VideoCommon::PipeDirty::DynState);
    }

    bool TouchStencilOp() {
        return ExchangePipeDirty(Dirty::StencilOp, VideoCommon::PipeDirty::DynState);
    }

    bool TouchBlending() {
        return ExchangePipeDirty(Dirty::Blending, VideoCommon::PipeDirty::Blend);
    }

    bool TouchBlendEnable() {
        return ExchangePipeDirty(Dirty::BlendEnable, VideoCommon::PipeDirty::Blend);
    }

    bool TouchBlendEquations() {
        return ExchangePipeDirty(Dirty::BlendEquations, VideoCommon::PipeDirty::Blend);
    }

    bool TouchColorMask() {
        return ExchangePipeDirty(Dirty::ColorMask, VideoCommon::PipeDirty::Blend);
    }

    bool TouchStencilTestEnable() {
        return ExchangePipeDirty(Dirty::StencilTestEnable, VideoCommon::PipeDirty::DynState);
    }

    bool TouchLogicOp() {
        return ExchangePipeDirty(Dirty::LogicOp, VideoCommon::PipeDirty::DynState);
    }

    bool TouchLineRasterizationMode() {
        return ExchangePipeDirty(Dirty::LineRasterizationMode, VideoCommon::PipeDirty::Core);
    }

    bool ChangePrimitiveTopology(Maxwell::PrimitiveTopology new_topology) {
        const bool has_changed = current_topology != new_topology;
        current_topology = new_topology;
        return has_changed;
    }

    void SetupTables(Tegra::Control::ChannelState& channel_state);

    void ChangeChannel(Tegra::Control::ChannelState& channel_state);

    /// Stops using the bound channel's flags, for when it goes away.
    void ClearChannel() {
        flags = &default_flags;
        pipeline_dirty_shadow = &default_pipeline_dirty_shadow;
    }

    /// EDEN_NX2_RENDER_UNLEND: GPURender uses its register view's flags while it plays an unlent
    /// draw. Returns the flags it used.
    Tegra::Engines::Maxwell3D::DirtyState::Flags* SwapFlags(
        Tegra::Engines::Maxwell3D::DirtyState::Flags* flags_) noexcept {
        return std::exchange(flags, flags_);
    }

    void InvalidateState();

private:
    static constexpr auto INVALID_TOPOLOGY = static_cast<Maxwell::PrimitiveTopology>(~0u);

    bool Exchange(std::size_t id, bool new_value) const noexcept {
        const bool is_dirty = (*flags)[id];
        if (is_dirty != new_value) {
            (*flags)[id] = new_value;
        }
        return is_dirty;
    }

    bool ExchangePipeDirty(std::size_t id, u8 pipe_bits) const noexcept {
        const bool is_dirty = (*flags)[id];
        if (is_dirty) {
            *pipeline_dirty_shadow |= pipe_bits;
            (*flags)[id] = false;
        }
        return is_dirty;
    }

    struct StencilProperties {
        u32 ref = 0;
        u32 write_mask = 0;
        u32 compare_mask = 0;
    };

    Tegra::Engines::Maxwell3D::DirtyState::Flags* flags;
    u8* pipeline_dirty_shadow;
    Tegra::Engines::Maxwell3D::DirtyState::Flags default_flags;
    u8 default_pipeline_dirty_shadow{VideoCommon::PipeDirty::All};
    Tegra::Engines::Maxwell3D::DirtyState::Flags invalidation_flags;
    Maxwell::PrimitiveTopology current_topology = INVALID_TOPOLOGY;
    bool two_sided_stencil = false;
    StencilProperties front{};
    StencilProperties back{};
    bool stencil_reset = false;
};

} // namespace Vulkan
